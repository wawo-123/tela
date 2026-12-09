#pragma once

#include "kernels/attn/attn.h"
#include "models/magi2/config.h"
#include "models/magi2/prompt_format.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>

namespace h3::magi2 {

struct RefinerOpenOptions {
  std::size_t vram_budget_bytes = 0;
  int device = -1;
  std::filesystem::path config_json;
  std::filesystem::path spill_dir;
  attn::Path attn_path = attn::Path::mma_int8;
  bool allow_cuda_graph = true;
};

struct RefinerStepInput {
  const float* video_latent = nullptr;
  const float* audio_latent = nullptr;
  int video_t = 0;
  int video_h = 0;
  int video_w = 0;
  int audio_len = 0;
  const Conditioning* cond = nullptr;
  float video_cfg = 1.0f;
  float audio_cfg = 1.0f;
};

struct RefinerStepOutput {
  float* video_velocity = nullptr;
  float* audio_velocity = nullptr;
};

class RefinerDit {
 public:
  static std::unique_ptr<RefinerDit> open(const std::filesystem::path& checkpoint,
                                          const RefinerOpenOptions& opts = {});

  ~RefinerDit() noexcept;
  RefinerDit(const RefinerDit&) = delete;
  RefinerDit& operator=(const RefinerDit&) = delete;
  RefinerDit(RefinerDit&& other) noexcept;
  RefinerDit& operator=(RefinerDit&& other) noexcept;

  const BackboneConfig& config() const noexcept;
  int device() const noexcept;
  int resident_layers() const noexcept;
  int ring_slots() const noexcept;
  bool is_direct_stream() const noexcept;
  std::size_t vram_budget_bytes() const noexcept;
  std::size_t graph_cache_size() const noexcept;
  std::size_t scratch_bytes(int video_t, int video_h, int video_w, int audio_tokens, int text_tokens,
                            bool cfg_dual = false) const;

  void set_vram_budget(std::size_t bytes);
  void release_vram() noexcept;

  void step_cfg(const RefinerStepInput& in, const RefinerStepOutput& out, cudaStream_t stream,
                const std::atomic<bool>* cancel = nullptr, std::function<void(int, int)> on_layer = {});

 private:
  struct Impl;
  explicit RefinerDit(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::magi2
