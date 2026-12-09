#pragma once

#include "core/bump.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "kernels/attn/attn.h"
#include "kernels/moe/moe.h"
#include "models/common/linear_slot.h"
#include "models/magi2/config.h"
#include "models/magi2/prompt_format.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace h3::magi2 {

inline constexpr model::WeightKind to_model_weight_kind(WeightKind k) noexcept {
  switch (k) {
    case WeightKind::bf16: return model::WeightKind::bf16;
    case WeightKind::int8_per_row: return model::WeightKind::int8_per_row;
    case WeightKind::int8_groupwise: return model::WeightKind::int8_groupwise;
    case WeightKind::w4a8_signmag: return model::WeightKind::w4a8_signmag;
  }
  return model::WeightKind::bf16;
}

struct PreviewOpenOptions {
  std::size_t vram_budget_bytes = 0;
  int device = -1;
  std::filesystem::path config_json;
  std::filesystem::path spill_dir;
  attn::Path attn_path = attn::Path::mma_int8;
  bool use_spark = false;
  float spark_topk = 0.25f;
};

struct PreviewStepInput {
  const float* video_latent = nullptr;
  const float* audio_latent = nullptr;
  int video_t = 0;
  int video_h = 0;
  int video_w = 0;
  int audio_len = 0;
  float timestep = 0.0f;
  const Conditioning* cond = nullptr;
  float video_cfg = 1.0f;
  float audio_cfg = 1.0f;
  bool use_ref_for_uncond = true;
};

struct PreviewStepOutput {
  float* video_velocity = nullptr;
  float* audio_velocity = nullptr;
};

class PreviewDit {
 public:
  static std::unique_ptr<PreviewDit> open(const std::filesystem::path& checkpoint,
                                          const PreviewOpenOptions& opts = {});

  ~PreviewDit() noexcept;
  PreviewDit(const PreviewDit&) = delete;
  PreviewDit& operator=(const PreviewDit&) = delete;
  PreviewDit(PreviewDit&& other) noexcept;
  PreviewDit& operator=(PreviewDit&& other) noexcept;

  const BackboneConfig& config() const noexcept;
  int device() const noexcept;
  int resident_layers() const noexcept;
  int ring_slots() const noexcept;
  bool is_direct_stream() const noexcept;
  std::size_t vram_budget_bytes() const noexcept;
  std::size_t scratch_bytes(int video_tokens, int ref_tokens, int audio_tokens, int text_tokens,
                            bool cfg_dual = true) const;

  void set_vram_budget(std::size_t bytes);
  void release_vram() noexcept;

  void step_cfg(const PreviewStepInput& in, const PreviewStepOutput& out, cudaStream_t stream,
                const std::atomic<bool>* cancel = nullptr, std::function<void(int, int)> on_layer = {});

 private:
  struct Impl;
  explicit PreviewDit(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

namespace detail {

inline constexpr std::size_t k_magi2_align_bytes = 256;

struct LinearOffs {
  model::LinearLayout layout{};
  std::size_t codes = 0;
  std::size_t scale = 0;
  std::size_t group_scale = 0;
  std::size_t channel_scale = 0;
  std::size_t inv_smooth = 0;
  std::size_t bias = 0;
  bool use_packed_name = false;
  bool use_qweight_name = false;
  bool use_scale_short = false;
};

struct MoeWeightOffs {
  h3::kernels::moe::Format fmt = h3::kernels::moe::Format::bf16;
  int flat_experts = 0;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int group_size = 0;
  bool needs_bf16_transpose = false;
  bool has_inv_smooth = false;
  bool inv_smooth_1d = false;
  std::string main_key;
  std::string scale_key;
  std::string gs_key;
  std::string cs_key;
  std::string inv_key;
  std::size_t weights = 0;
  std::size_t group_scale = 0;
  std::size_t channel_scale = 0;
  std::size_t inv_smooth = 0;
};

struct AdapterLayout {
  std::size_t vid_w = 0, vid_b = 0;
  std::size_t aud_w = 0, aud_b = 0;
  std::size_t txt_w = 0, txt_b = 0;
  std::size_t final_norm_v = 0, final_lin_v = 0;
  std::size_t final_norm_a = 0, final_lin_a = 0;
  std::size_t total_bytes = 0;
};

struct PreviewLayerLayout {
  BlockKind kind = BlockKind::mm_dense;
  int attn_mod = 1;
  int mlp_mod = 1;
  bool has_expert_bias = false;
  std::size_t meta_bytes = 0;
  std::size_t total_bytes = 0;

  std::size_t attn_pre_norm = 0, q_norm = 0, k_norm = 0, sinks = 0;
  std::size_t mhc_norm = 0;
  std::size_t alpha_pre_attn = 0, alpha_post_attn = 0, alpha_res_attn = 0;
  std::size_t alpha_pre_mlp = 0, alpha_post_mlp = 0, alpha_res_mlp = 0;
  std::size_t bias_pre_attn = 0, bias_post_attn = 0, bias_res_attn = 0;
  std::size_t bias_pre_mlp = 0, bias_post_mlp = 0, bias_res_mlp = 0;
  std::size_t phi_attn = 0, phi_mlp = 0;
  std::size_t mlp_pre_norm = 0;
  std::size_t router_gate = 0, router_bias = 0;

  LinearOffs linear_qkv{}, linear_g{}, linear_proj{};
  LinearOffs up_gate_proj{}, down_proj{};
  LinearOffs split_linear{}, merge_linear{};
  LinearOffs shared_fc1{}, shared_fc2{}, mm_shared_fc1{}, mm_shared_fc2{};
  MoeWeightOffs w_gate{}, w_up{}, w_down{};
};

std::string layer_pfx(int idx);
std::size_t bump_off(Bump& bump, std::size_t bytes);
LinearOffs probe_linear(const Safetensors& st, const std::string& stem, int expected_rows, int expected_cols,
                        bool& any_quant_fallback, model::WeightKind expected_kind);
void place_linear_offs(Bump& bump, LinearOffs& o);
model::LinearSlot bind_linear(const std::byte* base, const LinearOffs& o) noexcept;
model::LinearSlot slice_linear_rows(const model::LinearSlot& s, int row_begin, int row_count) noexcept;
void collect_linear_slices(const Safetensors& st, const std::string& stem, const LinearOffs& o,
                           std::vector<std::pair<std::size_t, ByteSource>>& out);
void read_f32_vec(const Safetensors& st, PinnedUploader& loader, const std::string& name, std::size_t expected_elems,
                  float add_bias, float* dst);
void apply_3d_rope(__nv_bfloat16* q, __nv_bfloat16* k, int tokens, int q_heads, int kv_heads, int head_dim,
                   const std::int64_t* pos_3d, cudaStream_t stream);
void load_adapters(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg, AdapterLayout& lay,
                   std::vector<std::byte>& host_out);
h3::kernels::moe::ExpertWeight bind_moe_head(const std::byte* base, const MoeWeightOffs& o, int head_idx,
                                             int experts_per_head) noexcept;
PreviewLayerLayout build_preview_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback, bool& can_direct);
void stage_preview_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const PreviewLayerLayout& lay, int layer_idx, std::byte* dst);
void collect_preview_layer_bulk(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                                const PreviewLayerLayout& lay, int layer_idx, std::byte* dst,
                                std::vector<std::pair<std::size_t, ByteSource>>& slices,
                                std::vector<HostCopy>& host_copies, bool stage_moe_to_host);
struct ModSegs {
  int video_begin = 0, video_count = 0;
  int audio_begin = 0, audio_count = 0;
  int text_begin = 0, text_count = 0;
  int total = 0;
};

inline std::pair<int, int> seg_range(const ModSegs& s, int m) noexcept {
  if (m == 0) return {s.video_begin, s.video_count};
  if (m == 1) return {s.audio_begin, s.audio_count};
  return {s.text_begin, s.text_count};
}

void run_mm_rms_norm(const __nv_bfloat16* x, const float* w, int num_mod, const ModSegs& segs, int cols, float eps,
                     __nv_bfloat16* out, cudaStream_t stream);
void run_mm_linear(nn::Ctx& c, const model::LinearSlot& full_slot, int num_mod, const ModSegs& segs,
                   const __nv_bfloat16* x, __nv_bfloat16* y);
void upload_layer_direct(PinnedUploader& uploader, const std::vector<Copy>& copies, std::byte* dst_dev,
                         cudaStream_t stream);
void run_f32_linear(const float* w, const float* x, float* y, const float* bias, int m, int n, int k,
                    cudaStream_t stream);
Pieces build_stream_pieces(int resident_layers, int total_layers, std::size_t slot_bytes, bool direct_stream,
                           const std::vector<std::vector<Copy>>& direct_copies, const LayerTable& table);
std::vector<std::int64_t> build_preview_positions(int t_tok, int h_tok, int w_tok,
                                                  const std::vector<RefImageLatent>& refs, int patch_h, int patch_w,
                                                  int n_audio, int n_text_prompt);

struct RefinerLayerLayout {
  int attn_mod = 1;
  int mlp_mod = 1;
  bool local_attn = true;
  bool headwise_gate = true;
  std::size_t meta_bytes = 0;
  std::size_t total_bytes = 0;
  std::size_t attn_pre_norm = 0, q_norm = 0, k_norm = 0, sinks = 0;
  std::size_t mlp_pre_norm = 0;
  LinearOffs linear_qkv{}, linear_g{}, linear_proj{};
  LinearOffs up_gate_proj{}, down_proj{};
};

RefinerLayerLayout build_refiner_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback);
void stage_refiner_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const RefinerLayerLayout& lay, int layer_idx, std::byte* dst);
void collect_refiner_layer_slices(const Safetensors& st, const BackboneConfig& cfg, const RefinerLayerLayout& lay,
                                  int layer_idx, std::vector<std::pair<std::size_t, ByteSource>>& slices);
std::vector<std::int64_t> build_refiner_positions_padded(int t_tok, int h_tok, int w_tok, int block_t, int block_h,
                                                         int block_w, int n_audio, int n_text, int total_padded);

}  // namespace detail

}  // namespace h3::magi2
