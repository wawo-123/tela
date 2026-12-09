#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {

enum class Sampler : std::uint8_t {
  lcm,
  euler,
  piflow,
  res_multistep,
  er_sde,
  euler_ancestral,
  dpmpp_2m,
  dpmpp_2m_sde,
  dpmpp_3m_sde,
  flow_unipc,
};

inline constexpr std::pair<std::string_view, Sampler> sampler_names[] = {
    {"lcm", Sampler::lcm},
    {"euler", Sampler::euler},
    {"piflow", Sampler::piflow},
    {"res_multistep", Sampler::res_multistep},
    {"er_sde", Sampler::er_sde},
    {"euler_ancestral", Sampler::euler_ancestral},
    {"dpmpp_2m", Sampler::dpmpp_2m},
    {"dpmpp_2m_sde", Sampler::dpmpp_2m_sde},
    {"dpmpp_3m_sde", Sampler::dpmpp_3m_sde},
    {"flow_unipc", Sampler::flow_unipc},
};

constexpr int history_count(Sampler sampler) noexcept {
  switch (sampler) {
    case Sampler::lcm:
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::euler_ancestral: return 0;
    case Sampler::res_multistep:
    case Sampler::dpmpp_2m:
    case Sampler::dpmpp_2m_sde:
    case Sampler::flow_unipc: return 1;
    case Sampler::er_sde:
    case Sampler::dpmpp_3m_sde: return 2;
  }
  return 0;
}

constexpr bool needs_step_noise(Sampler sampler) noexcept {
  switch (sampler) {
    case Sampler::lcm:
    case Sampler::er_sde:
    case Sampler::euler_ancestral:
    case Sampler::dpmpp_2m_sde:
    case Sampler::dpmpp_3m_sde: return true;
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::res_multistep:
    case Sampler::dpmpp_2m:
    case Sampler::flow_unipc: return false;
  }
  return false;
}

int noise_count(Sampler sampler, std::span<const float> sigmas);

struct StepCoeffs {
  float c_x = 0.f;
  float w0 = 0.f;
  float w1 = 0.f;
  float w2 = 0.f;
  float c_eps = 0.f;
};

StepCoeffs step_coeffs(Sampler sampler, std::span<const float> sigmas, int step, float shift = 0.f);

inline float shift_sigma(float sigma, float from, float to) noexcept {
  const float base = sigma / (from + sigma * (1.f - from));
  return to * base / (1.f + (to - 1.f) * base);
}

std::vector<float> shifted_schedule(int steps, float shift, float max_raw_t = 1.f,
                                    float final_step_size_scale = 0.5f, float min_raw_t = 0.f);

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold = -1.f);
void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold = -1.f, std::size_t video_floats = 0);
void linear(float* x, const float* d0, const float* d1, const float* d2, const float* eps, std::size_t floats,
            StepCoeffs coeffs, cudaStream_t stream);
void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream);

}

}
