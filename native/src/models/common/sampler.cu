#include "models/common/sampler.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::model {
namespace {

constexpr int k_threads = 256;
constexpr int k_er_sde_quad_pts = 200;

__device__ float blend(float a, float p, float b, float q) { return __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)); }

__device__ __forceinline__ float effective_mask(float m, std::size_t i, std::size_t video_floats, float diff_threshold) {
  if (diff_threshold >= 0.f && i < video_floats) return (m > 1e-6f && m > diff_threshold) ? 1.f : 0.f;
  return m;
}

__global__ void mask_input_kernel(const float* __restrict__ x, const float* __restrict__ noise,
                                  const float* __restrict__ clean, const float* __restrict__ mask,
                                  float* __restrict__ x_in, std::size_t video_floats, std::size_t floats, float aug,
                                  float audio_factor, float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
  const float injected =
      i < video_floats ? blend(aug, clean[i], 1.f - aug, noise[i]) : __fmul_rn(clean[i], audio_factor);
  x_in[i] = blend(x[i], m, injected, 1.f - m);
}

__global__ void mask_output_kernel(const float* __restrict__ clean, const float* __restrict__ mask,
                                   float* __restrict__ denoised, std::size_t video_floats, std::size_t floats,
                                   float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
    denoised[i] = blend(denoised[i], m, clean[i], 1.f - m);
  }
}

__global__ void step_linear_kernel(float* __restrict__ x, const float* __restrict__ d0, const float* __restrict__ d1,
                                   const float* __restrict__ d2, const float* __restrict__ eps, std::size_t floats,
                                   StepCoeffs c) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  float acc = c.c_x != 0.f ? __fmul_rn(c.c_x, x[i]) : 0.f;
  if (c.w0 != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.w0, d0[i]));
  if (c.w1 != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.w1, d1[i]));
  if (c.w2 != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.w2, d2[i]));
  if (c.c_eps != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.c_eps, eps[i]));
  x[i] = acc;
}

__global__ void cfg_combine_kernel(float* __restrict__ cond, const float* __restrict__ uncond, float cfg_scale,
                                   std::size_t floats) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float diff = __fsub_rn(cond[i], uncond[i]);
    cond[i] = __fadd_rn(uncond[i], __fmul_rn(cfg_scale, diff));
  }
}

void copy_floats(const float* from, float* to, std::size_t floats, cudaStream_t stream) {
  if (from != to && floats > 0)
    CUDA_CHECK(cudaMemcpyAsync(to, from, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

double effective_sigma(std::span<const float> sigmas, int idx, float shift) noexcept {
  if (idx == 0 && sigmas[0] == 1.f) {
    const double s = (std::isfinite(shift) && shift > 0.f) ? double(shift) : 1.0;
    constexpr double k_t0 = 1.0 - 1e-4;
    double sigma0 = (s * k_t0) / (1.0 + (s - 1.0) * k_t0);
    if (sigmas.size() >= 2 && std::isfinite(sigmas[1]) && sigmas[1] < 1.f && sigma0 <= double(sigmas[1]))
      sigma0 = 0.5 * (1.0 + double(sigmas[1]));
    return sigma0;
  }
  return double(sigmas[idx]);
}

void require_open_unit_sigma(double sigma, const char* sampler_name) {
  if (!std::isfinite(sigma) || !(sigma > 0.0 && sigma < 1.0))
    throw std::runtime_error(std::string("sampler: ") + sampler_name + " requires sigmas in (0, 1)");
}

double er_g(double lam) noexcept { return lam * (std::exp(std::pow(lam, 0.3)) + 10.0); }

double log_snr(double sigma) noexcept { return std::log((1.0 - sigma) / sigma); }

StepCoeffs pack_coeffs(double c_x, double w0, double w1 = 0.0, double w2 = 0.0, double c_eps = 0.0) noexcept {
  return {float(c_x), float(w0), float(w1), float(w2), float(c_eps)};
}

StepCoeffs euler_coeffs(double sigma_s, double sigma_t) noexcept {
  const double c_x = sigma_t / sigma_s;
  return pack_coeffs(c_x, 1.0 - c_x);
}

StepCoeffs euler_ancestral_coeffs(double sigma_s, double sigma_t) {
  if (!(sigma_t < sigma_s && sigma_t < 1.0))
    throw std::runtime_error("sampler: euler_ancestral requires decreasing sigmas below 1");
  const double sigma_down = sigma_t * (sigma_t / sigma_s);
  const double r_scale = (1.0 - sigma_t) / (1.0 - sigma_down);
  const double ratio = sigma_down / sigma_s;
  const double c_x = r_scale * ratio;
  const double w0 = r_scale * (1.0 - ratio);
  const double scaled_down = r_scale * sigma_down;
  const double c_eps = std::sqrt(std::max(0.0, sigma_t * sigma_t - scaled_down * scaled_down));
  return pack_coeffs(c_x, w0, 0.0, 0.0, c_eps);
}

StepCoeffs res_multistep_coeffs(std::span<const float> sigmas, int step, double sigma_s, double sigma_t) {
  if (step == 0) return euler_coeffs(sigma_s, sigma_t);
  const double sigma_prev = double(sigmas[step - 1]);
  if (!std::isfinite(sigma_prev)) throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sigma_prev > 0.0)) return euler_coeffs(sigma_s, sigma_t);
  const double h = std::log(sigma_s / sigma_t);
  const double c2 = std::log(sigma_s / sigma_prev) / h;
  if (!(h > 0.0) || !(std::fabs(c2) > 1e-12)) return euler_coeffs(sigma_s, sigma_t);
  const double phi1 = -std::expm1(-h) / h;
  const double phi2 = (1.0 - phi1) / h;
  const double b2 = phi2 / c2;
  const double b1 = phi1 - b2;
  return pack_coeffs(std::exp(-h), h * b1, h * b2);
}

StepCoeffs dpmpp_2m_coeffs(std::span<const float> sigmas, int step, double sigma_s, double sigma_t) {
  if (step == 0) return euler_coeffs(sigma_s, sigma_t);
  const double sigma_prev = double(sigmas[step - 1]);
  if (!std::isfinite(sigma_prev)) throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sigma_prev > 0.0)) return euler_coeffs(sigma_s, sigma_t);
  const double h = std::log(sigma_s / sigma_t);
  const double h_last = std::log(sigma_prev / sigma_s);
  const double r = h_last / h;
  if (!(h > 0.0) || !(r > 1e-12)) return euler_coeffs(sigma_s, sigma_t);
  const double c_x = sigma_t / sigma_s;
  const double gamma = 1.0 - c_x;
  return pack_coeffs(c_x, gamma * (1.0 + 1.0 / (2.0 * r)), -gamma / (2.0 * r));
}

StepCoeffs flow_unipc_coeffs(std::span<const float> sigmas, int step, double sigma_s_raw, double sigma_t, float shift) {
  if (step == 0) return euler_coeffs(sigma_s_raw, sigma_t);
  const double sigma_s = effective_sigma(sigmas, step, shift);
  const double sigma_prev = effective_sigma(sigmas, step - 1, shift);
  require_open_unit_sigma(sigma_s, "flow_unipc");
  require_open_unit_sigma(sigma_t, "flow_unipc");
  require_open_unit_sigma(sigma_prev, "flow_unipc");
  const double lam_s = log_snr(sigma_s);
  const double lam_t = log_snr(sigma_t);
  const double lam_prev = log_snr(sigma_prev);
  const double h = lam_t - lam_s;
  const double h_prev = lam_s - lam_prev;
  const double r = h_prev / h;
  if (!(h > 0.0) || !(r > 1e-12)) return euler_coeffs(sigma_s, sigma_t);
  const double c_x = sigma_t / sigma_s;
  const double gamma = (1.0 - sigma_t) * (-std::expm1(-h));
  const double corr = gamma / (2.0 * r);
  return pack_coeffs(c_x, gamma + corr, -corr);
}

StepCoeffs er_sde_coeffs(std::span<const float> sigmas, int step, double sigma_t, float shift) {
  const double sigma_s = effective_sigma(sigmas, step, shift);
  require_open_unit_sigma(sigma_s, "er_sde");
  require_open_unit_sigma(sigma_t, "er_sde");
  const double alpha_s = 1.0 - sigma_s;
  const double alpha_t = 1.0 - sigma_t;
  const double lam_s = sigma_s / alpha_s;
  const double lam_t = sigma_t / alpha_t;
  const double g_s = er_g(lam_s);
  const double g_t = er_g(lam_t);
  const double r = g_t / g_s;
  const double c_x = (alpha_t / alpha_s) * r;
  double w0 = alpha_t * (1.0 - r);
  double w1 = 0.0;
  double w2 = 0.0;
  const double lam_s_r = lam_s * r;
  const double c_eps = alpha_t * std::sqrt(std::max(0.0, lam_t * lam_t - lam_s_r * lam_s_r));

  if (step >= 1) {
    const double sigma_p1 = effective_sigma(sigmas, step - 1, shift);
    require_open_unit_sigma(sigma_p1, "er_sde");
    const double sigma_p2 = step >= 2 ? effective_sigma(sigmas, step - 2, shift) : 0.5;
    if (step >= 2) require_open_unit_sigma(sigma_p2, "er_sde");
    const double delta = lam_t - lam_s;
    const double h_int = -delta / double(k_er_sde_quad_pts);
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (int k = 0; k < k_er_sde_quad_pts; ++k) {
      const double lam_k = lam_t + double(k) * h_int;
      const double inv_g = 1.0 / er_g(lam_k);
      sum1 += inv_g;
      sum2 += (lam_k - lam_s) * inv_g;
    }
    const double s1 = h_int * sum1;
    const double k2 = alpha_t * (delta + s1 * g_t);
    const double lam_p1 = sigma_p1 / (1.0 - sigma_p1);
    const double d1 = lam_s - lam_p1;
    if (std::fabs(d1) > 1e-12) {
      w0 += k2 / d1;
      w1 -= k2 / d1;
      if (step >= 2) {
        const double s2 = h_int * sum2;
        const double k3 = alpha_t * (0.5 * delta * delta + s2 * g_t);
        const double lam_p2 = sigma_p2 / (1.0 - sigma_p2);
        const double d2 = lam_p1 - lam_p2;
        const double d02 = 0.5 * (lam_s - lam_p2);
        if (std::fabs(d2) > 1e-12 && std::fabs(d02) > 1e-12) {
          w0 += k3 / (d02 * d1);
          w1 -= (k3 / d02) * (1.0 / d1 + 1.0 / d2);
          w2 += k3 / (d02 * d2);
        }
      }
    }
  }
  return pack_coeffs(c_x, w0, w1, w2, c_eps);
}

StepCoeffs dpmpp_sde_coeffs(std::span<const float> sigmas, int step, double sigma_t, float shift, bool third_order) {
  const double sigma_s = effective_sigma(sigmas, step, shift);
  require_open_unit_sigma(sigma_s, "dpmpp_sde");
  require_open_unit_sigma(sigma_t, "dpmpp_sde");
  const double lam_i = log_snr(sigma_s);
  const double lam_t = log_snr(sigma_t);
  const double h = lam_t - lam_i;
  const double h_eta = h * 2.0;
  const double e1 = -std::expm1(-h_eta);
  const double c_x = (sigma_t / sigma_s) * std::exp(-h);
  double w0 = (1.0 - sigma_t) * e1;
  double w1 = 0.0;
  double w2 = 0.0;
  const double c_eps = sigma_t * std::sqrt(std::max(0.0, -std::expm1(-2.0 * h)));

  if (step >= 1) {
    const double sigma_p1 = effective_sigma(sigmas, step - 1, shift);
    require_open_unit_sigma(sigma_p1, "dpmpp_sde");
    const double sigma_p2 = (third_order && step >= 2) ? effective_sigma(sigmas, step - 2, shift) : 0.5;
    if (third_order && step >= 2) require_open_unit_sigma(sigma_p2, "dpmpp_sde");
    if (h > 0.0) {
      const double lam_p1 = log_snr(sigma_p1);
      const double r0 = (lam_i - lam_p1) / h;
      if (r0 > 1e-12) {
        const double phi2 = third_order ? std::expm1(-h_eta) / h_eta + 1.0 : 0.0;
        if (!third_order || step == 1) {
          const double k = (third_order ? (1.0 - sigma_t) * phi2 : 0.5 * w0) / r0;
          w0 += k;
          w1 = -k;
        } else {
          const double r1 = (lam_p1 - log_snr(sigma_p2)) / h;
          if (r1 > 1e-12) {
            const double c1 = (1.0 - sigma_t) * phi2;
            const double c2 = -(1.0 - sigma_t) * (phi2 / h_eta - 0.5);
            const double ka = (c1 * (2.0 * r0 + r1) + c2) / (r0 * (r0 + r1));
            const double kb = (c1 * r0 + c2) / (r1 * (r0 + r1));
            w0 += ka;
            w1 = -(ka + kb);
            w2 = kb;
          }
        }
      }
    }
  }
  return pack_coeffs(c_x, w0, w1, w2, c_eps);
}

}

int noise_count(Sampler sampler, std::span<const float> sigmas) {
  if (sigmas.size() < 2)
    throw std::runtime_error("sampler: sigmas needs at least 2 entries, got " + std::to_string(sigmas.size()));
  if (!std::isfinite(sigmas.back()))
    throw std::runtime_error("sampler: terminal sigma must be finite");
  if (!needs_step_noise(sampler)) return 0;
  return sigmas.back() > 0.f ? int(sigmas.size()) - 1 : int(sigmas.size()) - 2;
}

StepCoeffs step_coeffs(Sampler sampler, std::span<const float> sigmas, int step, float shift) {
  if (sigmas.size() < 2) throw std::runtime_error("sampler: sigmas needs at least 2 entries");
  if (step < 0 || std::size_t(step + 1) >= sigmas.size())
    throw std::runtime_error("sampler: step " + std::to_string(step) + " out of range for " +
                             std::to_string(sigmas.size()) + " sigmas");
  const double sigma_s = double(sigmas[step]);
  const double sigma_t = double(sigmas[step + 1]);
  if (!std::isfinite(sigma_s) || !std::isfinite(sigma_t))
    throw std::runtime_error("sampler: sigmas must be finite");
  if (sigma_t <= 0.0) return {0.f, 1.f, 0.f, 0.f, 0.f};
  if (sampler == Sampler::lcm) return pack_coeffs(0.0, 1.0 - sigma_t, 0.0, 0.0, sigma_t);
  if (!(sigma_s > 0.0)) throw std::runtime_error("sampler: step requires positive current sigma");
  switch (sampler) {
    case Sampler::euler:
    case Sampler::piflow: return euler_coeffs(sigma_s, sigma_t);
    case Sampler::res_multistep: return res_multistep_coeffs(sigmas, step, sigma_s, sigma_t);
    case Sampler::er_sde: return er_sde_coeffs(sigmas, step, sigma_t, shift);
    case Sampler::euler_ancestral: return euler_ancestral_coeffs(sigma_s, sigma_t);
    case Sampler::dpmpp_2m: return dpmpp_2m_coeffs(sigmas, step, sigma_s, sigma_t);
    case Sampler::dpmpp_2m_sde: return dpmpp_sde_coeffs(sigmas, step, sigma_t, shift, false);
    case Sampler::dpmpp_3m_sde: return dpmpp_sde_coeffs(sigmas, step, sigma_t, shift, true);
    case Sampler::flow_unipc: return flow_unipc_coeffs(sigmas, step, sigma_s, sigma_t, shift);
    case Sampler::lcm: break;
  }
  throw std::runtime_error("sampler: unknown sampler");
}

std::vector<float> shifted_schedule(int steps, float shift, float max_raw_t, float final_step_size_scale,
                                    float min_raw_t) {
  if (steps < 1) throw std::runtime_error("shifted_schedule: steps must be at least 1");
  if (!std::isfinite(shift) || !(shift > 0.f))
    throw std::runtime_error("shifted_schedule: shift must be finite and positive");
  if (!std::isfinite(final_step_size_scale) || !(final_step_size_scale > 0.f))
    throw std::runtime_error("shifted_schedule: final_step_size_scale must be finite and positive");
  if (!std::isfinite(min_raw_t) || !std::isfinite(max_raw_t) || min_raw_t < 0.f || max_raw_t > 1.f ||
      min_raw_t >= max_raw_t)
    throw std::runtime_error("shifted_schedule: require 0 <= min_raw_t < max_raw_t <= 1");

  const double min_t = double(min_raw_t);
  const double max_t = double(max_raw_t);
  const double scale = double(final_step_size_scale);
  const double sh = double(shift);
  const double end_t = (max_t - min_t) * scale / (double(steps - 1) + scale) + min_t;
  std::vector<float> sigmas;
  sigmas.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const double raw_t = (steps == 1) ? max_t : max_t + (end_t - max_t) * (double(i) / double(steps - 1));
    sigmas.push_back(float((sh * raw_t) / (1.0 + (sh - 1.0) * raw_t)));
  }
  sigmas.push_back(0.f);
  for (std::size_t i = 1; i < sigmas.size(); ++i)
    if (!(sigmas[i] < sigmas[i - 1]))
      throw std::runtime_error("shifted_schedule: parameters produced a non-strictly-decreasing sigma schedule");
  return sigmas;
}

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold) {
  if (mask == nullptr) return copy_floats(x, x_in, floats, stream);
  if (floats == 0) return;
  mask_input_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      x, noise, clean, mask, x_in, video_floats, floats, aug, audio_factor, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold, std::size_t video_floats) {
  if (mask == nullptr || floats == 0) return;
  mask_output_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      clean, mask, denoised, video_floats, floats, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void linear(float* x, const float* d0, const float* d1, const float* d2, const float* eps, std::size_t floats,
            StepCoeffs c, cudaStream_t stream) {
  if (floats == 0) return;
  if (!std::isfinite(c.c_x) || !std::isfinite(c.w0) || !std::isfinite(c.w1) ||
      !std::isfinite(c.w2) || !std::isfinite(c.c_eps))
    throw std::runtime_error("sampler: non-finite step coefficients");
  if (x == nullptr) throw std::runtime_error("sampler: latent buffer is null");
  if (c.c_x == 0.f && c.w0 == 1.f && c.w1 == 0.f && c.w2 == 0.f && c.c_eps == 0.f) {
    if (d0 == nullptr) throw std::runtime_error("sampler: denoised buffer is null");
    return copy_floats(d0, x, floats, stream);
  }
  if (c.w0 != 0.f && d0 == nullptr) throw std::runtime_error("sampler: denoised buffer is null");
  if (c.w1 != 0.f && d1 == nullptr) throw std::runtime_error("sampler: previous denoised buffer is null");
  if (c.w2 != 0.f && d2 == nullptr) throw std::runtime_error("sampler: second previous denoised buffer is null");
  if (c.c_eps != 0.f && eps == nullptr) throw std::runtime_error("sampler: step noise buffer is null");
  step_linear_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(x, d0, d1, d2, eps, floats, c);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream) {
  if (floats == 0 || cfg_scale <= 1.f) return;
  cfg_combine_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(cond_in_out, uncond, cfg_scale, floats);
  CUDA_CHECK(cudaGetLastError());
}

}

}
