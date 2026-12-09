#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::magi2 {

inline constexpr int k_audio_sample_rate = 44100;
inline constexpr int k_audio_model_rate = 51200;

struct OobleckConfig {
  int latent_dim = 64;
  int out_channels = 2;
  int downsampling_ratio = 2048;
  bool final_tanh = false;
  std::vector<int> block_in_ch;
  std::vector<int> block_out_ch;
  std::vector<int> block_strides;

  static OobleckConfig probe(const Safetensors& st);
};

struct DecodedAudio {
  std::vector<float> interleaved;
  int samples = 0;
  int channels = 2;
  int rate = k_audio_sample_rate;
};

DecodedAudio resample_and_align(std::span<const float> raw_interleaved_stereo, int frame_count = 0,
                                float fps = 25.0f);

class OobleckDecoder {
 public:
  struct ConvSpec {
    std::size_t weight = 0;
    std::size_t bias = 0;
    bool has_bias = false;
    int in_ch = 0;
    int out_ch = 0;
    int taps = 0;
  };

  struct SnakeSpec {
    std::size_t alpha = 0;
    std::size_t inv_beta = 0;
    int ch = 0;
  };

  struct ResUnitSpec {
    SnakeSpec act1;
    ConvSpec conv1;
    SnakeSpec act2;
    ConvSpec conv2;
    int dilation = 1;
  };

  struct BlockSpec {
    SnakeSpec act;
    ConvSpec up;
    int stride = 1;
    ResUnitSpec units[3];
  };

  struct Layout {
    OobleckConfig cfg;
    ConvSpec stem;
    std::vector<BlockSpec> blocks;
    SnakeSpec final_act;
    ConvSpec final_conv;
    std::size_t weight_floats = 0;
    std::size_t weight_bytes = 0;
  };

  static std::unique_ptr<OobleckDecoder> load(const std::filesystem::path& path, int device = 0,
                                              bool tf32 = false, bool final_tanh = false);
  static std::unique_ptr<OobleckDecoder> load(const Safetensors& st, int device = 0, bool tf32 = false,
                                              bool final_tanh = false);

  ~OobleckDecoder() noexcept;
  OobleckDecoder(const OobleckDecoder&) = delete;
  OobleckDecoder& operator=(const OobleckDecoder&) = delete;
  OobleckDecoder(OobleckDecoder&& other) noexcept;
  OobleckDecoder& operator=(OobleckDecoder&& other) noexcept;

  const OobleckConfig& config() const noexcept { return layout_.cfg; }
  std::size_t weight_bytes() const noexcept { return layout_.weight_bytes; }
  std::size_t scratch_bytes(int steps) const;

  std::vector<float> decode_raw(const float* latent_t_c, int steps, cudaStream_t stream);
  DecodedAudio decode(const float* latent_t_c, int steps, int frame_count, float fps, cudaStream_t stream);

 private:
  OobleckDecoder(Layout layout, Arena weights, int device, bool tf32) noexcept;

  Layout layout_;
  Arena weights_;
  Arena scratch_;
  int device_ = 0;
  bool tf32_ = false;
};

}  // namespace h3::magi2
