#pragma once

#include "core/check.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace h3::magi2 {

struct ZeroSnrDdpmParams {
  double linear_start = 0.00085;
  double linear_end = 0.0120;
  int num_timesteps = 1000;
  double shift_scale = 1.0;
  bool keep_start = false;
  bool post_shift = false;
};

inline std::vector<float> zero_snr_ddpm_sigmas(int n = 1000, bool do_append_zero = false, bool flip = true,
                                               ZeroSnrDdpmParams p = {}) {
  H3_CHECK(p.num_timesteps >= 2, "zero_snr_ddpm_sigmas: num_timesteps must be >= 2");
  H3_CHECK(n >= 1 && n <= p.num_timesteps, "zero_snr_ddpm_sigmas: n must be in [1, num_timesteps]");
  H3_CHECK(p.linear_start > 0.0 && p.linear_end > p.linear_start && p.linear_end < 1.0,
           "zero_snr_ddpm_sigmas: invalid linear_start/linear_end");

  double linear_start = p.linear_start;
  if (p.keep_start && !p.post_shift) {
    linear_start = linear_start / (p.shift_scale + (1.0 - p.shift_scale) * linear_start);
  }

  const double s0 = std::sqrt(linear_start);
  const double s1 = std::sqrt(p.linear_end);
  std::vector<double> alphas_cumprod(static_cast<std::size_t>(p.num_timesteps));
  double prod = 1.0;
  for (int i = 0; i < p.num_timesteps; ++i) {
    const double sqrt_b = s0 + (s1 - s0) * static_cast<double>(i) / static_cast<double>(p.num_timesteps - 1);
    const double beta = sqrt_b * sqrt_b;
    prod *= (1.0 - beta);
    alphas_cumprod[static_cast<std::size_t>(i)] =
        p.post_shift ? prod : (prod / (p.shift_scale + (1.0 - p.shift_scale) * prod));
  }

  std::vector<float> a(static_cast<std::size_t>(n));
  if (n < p.num_timesteps) {
    for (int k = 0; k < n; ++k) {
      const double pos = static_cast<double>(p.num_timesteps - 1) -
                         static_cast<double>(p.num_timesteps - 1) * static_cast<double>(k) / static_cast<double>(n);
      const int idx = std::clamp(static_cast<int>(pos), 0, p.num_timesteps - 1);
      a[static_cast<std::size_t>(n - 1 - k)] = std::sqrt(static_cast<float>(alphas_cumprod[static_cast<std::size_t>(idx)]));
    }
  } else {
    for (int i = 0; i < n; ++i) a[static_cast<std::size_t>(i)] = std::sqrt(static_cast<float>(alphas_cumprod[static_cast<std::size_t>(i)]));
  }

  const float a0 = a.front();
  const float at = a.back();
  const float denom = a0 - at;
  const float scale = denom > 0.0f ? (a0 / denom) : 1.0f;
  for (float& v : a) {
    v = (v - at) * scale;
    if (p.post_shift) {
      const float sq = v * v;
      v = std::sqrt(sq / (static_cast<float>(p.shift_scale) + (1.0f - static_cast<float>(p.shift_scale)) * sq));
    }
  }

  std::reverse(a.begin(), a.end());
  if (do_append_zero) a.push_back(0.0f);
  if (flip) std::reverse(a.begin(), a.end());
  return a;
}

inline std::vector<float> flow_shifted_sigmas(int num_steps, float shift, int num_train_timesteps = 1000) {
  H3_CHECK(num_steps >= 1 && num_train_timesteps >= 1, "flow_shifted_sigmas: invalid step count");
  H3_CHECK(shift > 0.0f && std::isfinite(shift), "flow_shifted_sigmas: shift must be positive and finite");

  const double sigma_max = 1.0 - 1.0 / static_cast<double>(num_train_timesteps);
  const double sigma_min = 0.0;
  const double s = static_cast<double>(shift);
  std::vector<float> sigmas(static_cast<std::size_t>(num_steps + 1), 0.0f);
  for (int i = 0; i < num_steps; ++i) {
    const double raw = sigma_max + (sigma_min - sigma_max) * static_cast<double>(i) / static_cast<double>(num_steps);
    sigmas[static_cast<std::size_t>(i)] = static_cast<float>((s * raw) / (1.0 + (s - 1.0) * raw));
  }
  sigmas[static_cast<std::size_t>(num_steps)] = 0.0f;
  return sigmas;
}

struct FlowUniPcCoeffs {
  float c_x = 0.0f;
  float c_m0 = 0.0f;
  float c_m1 = 0.0f;
  float c_mt = 0.0f;
  bool active = false;
};

struct FlowUniPcSchedule {
  std::vector<float> sigmas;
  int solver_order = 2;
  bool lower_order_final = true;

  static FlowUniPcSchedule make(int num_steps, float shift, int solver_order = 2, bool lower_order_final = true) {
    H3_CHECK(solver_order == 1 || solver_order == 2, "FlowUniPcSchedule: solver_order must be 1 or 2");
    return {flow_shifted_sigmas(num_steps, shift), solver_order, lower_order_final};
  }

  int steps() const noexcept { return sigmas.empty() ? 0 : static_cast<int>(sigmas.size()) - 1; }

  int effective_order(int step_index, int lower_order_nums) const noexcept {
    const int n = steps();
    const int cap = lower_order_final ? std::min(solver_order, n - step_index) : solver_order;
    return std::max(1, std::min(cap, lower_order_nums + 1));
  }

  FlowUniPcCoeffs corrector_coeffs(int step_index, int prev_order) const {
    if (step_index <= 0) return {};
    const double s_t = static_cast<double>(sigmas[static_cast<std::size_t>(step_index)]);
    const double s_0 = static_cast<double>(sigmas[static_cast<std::size_t>(step_index - 1)]);
    const double a_t = 1.0 - s_t;
    const double a_0 = 1.0 - s_0;
    const double lam_t = std::log(a_t) - std::log(s_t);
    const double lam_0 = std::log(a_0) - std::log(s_0);
    const double h = lam_t - lam_0;
    const double hh = -h;
    const double h_phi_1 = std::expm1(hh);
    const double b_h = h_phi_1;

    FlowUniPcCoeffs c{};
    c.active = true;
    c.c_x = static_cast<float>(s_t / s_0);

    if (prev_order == 1) {
      const double rho_t = 0.5;
      c.c_m0 = static_cast<float>(-a_t * h_phi_1 + a_t * b_h * rho_t);
      c.c_mt = static_cast<float>(-a_t * b_h * rho_t);
      return c;
    }

    const double s_1 = static_cast<double>(sigmas[static_cast<std::size_t>(step_index - 2)]);
    const double a_1 = 1.0 - s_1;
    const double lam_1 = std::log(a_1) - std::log(s_1);
    const double r0 = (lam_1 - lam_0) / h;

    const double h_phi_2 = h_phi_1 / hh - 1.0;
    const double h_phi_3 = h_phi_2 / hh - 0.5;
    const double b0 = h_phi_2 / b_h;
    const double b1 = 2.0 * h_phi_3 / b_h;

    const double det = 1.0 - r0;
    const double rho_0 = (b0 - b1) / det;
    const double rho_t = (b1 - r0 * b0) / det;
    const double w1 = rho_0 / r0;
    c.c_m0 = static_cast<float>(-a_t * h_phi_1 + a_t * b_h * (w1 + rho_t));
    c.c_m1 = static_cast<float>(-a_t * b_h * w1);
    c.c_mt = static_cast<float>(-a_t * b_h * rho_t);
    return c;
  }

  FlowUniPcCoeffs predictor_coeffs(int step_index, int order) const {
    const double s_t = static_cast<double>(sigmas[static_cast<std::size_t>(step_index + 1)]);
    const double s_0 = static_cast<double>(sigmas[static_cast<std::size_t>(step_index)]);

    FlowUniPcCoeffs c{};
    c.active = true;
    if (s_t <= 0.0) {
      c.c_x = 0.0f;
      c.c_m0 = 1.0f;
      return c;
    }

    const double a_t = 1.0 - s_t;
    const double a_0 = 1.0 - s_0;
    if (a_0 <= 0.0) {
      c.c_x = static_cast<float>(s_t / s_0);
      c.c_m0 = static_cast<float>(a_t);
      return c;
    }
    const double lam_t = std::log(a_t) - std::log(s_t);
    const double lam_0 = std::log(a_0) - std::log(s_0);
    const double h = lam_t - lam_0;
    const double hh = -h;
    const double h_phi_1 = std::expm1(hh);
    const double b_h = h_phi_1;

    c.c_x = static_cast<float>(s_t / s_0);
    if (order == 1) {
      c.c_m0 = static_cast<float>(-a_t * h_phi_1);
      return c;
    }

    const double s_1 = static_cast<double>(sigmas[static_cast<std::size_t>(step_index - 1)]);
    const double a_1 = 1.0 - s_1;
    const double lam_1 = std::log(a_1) - std::log(s_1);
    const double r0 = (lam_1 - lam_0) / h;
    const double w1 = 0.5 / r0;
    c.c_m0 = static_cast<float>(-a_t * h_phi_1 + a_t * b_h * w1);
    c.c_m1 = static_cast<float>(-a_t * b_h * w1);
    return c;
  }
};

class FlowUniPcHostSolver {
 public:
  explicit FlowUniPcHostSolver(FlowUniPcSchedule schedule) : sched_(std::move(schedule)) {}

  void step(std::span<float> sample, std::span<const float> model_output) {
    H3_CHECK(sample.size() == model_output.size(), "FlowUniPcHostSolver::step: size mismatch");
    H3_CHECK(step_index_ < sched_.steps(), "FlowUniPcHostSolver::step: step_index out of range");

    const std::size_t n = sample.size();
    const float sigma_cur = sched_.sigmas[static_cast<std::size_t>(step_index_)];
    std::vector<float> x0_pred(n);
    for (std::size_t i = 0; i < n; ++i) x0_pred[i] = sample[i] - sigma_cur * model_output[i];

    if (step_index_ > 0 && !last_sample_.empty()) {
      const FlowUniPcCoeffs cc = sched_.corrector_coeffs(step_index_, this_order_);
      for (std::size_t i = 0; i < n; ++i) {
        float acc = cc.c_x * last_sample_[i] + cc.c_m0 * model_outputs_[1][i] + cc.c_mt * x0_pred[i];
        if (cc.c_m1 != 0.0f) acc += cc.c_m1 * model_outputs_[0][i];
        sample[i] = acc;
      }
    }

    model_outputs_[0] = std::move(model_outputs_[1]);
    model_outputs_[1] = std::move(x0_pred);

    this_order_ = sched_.effective_order(step_index_, lower_order_nums_);
    last_sample_.assign(sample.begin(), sample.end());

    const FlowUniPcCoeffs pc = sched_.predictor_coeffs(step_index_, this_order_);
    for (std::size_t i = 0; i < n; ++i) {
      float acc = pc.c_x * sample[i] + pc.c_m0 * model_outputs_[1][i];
      if (pc.c_m1 != 0.0f) acc += pc.c_m1 * model_outputs_[0][i];
      sample[i] = acc;
    }

    if (lower_order_nums_ < sched_.solver_order) ++lower_order_nums_;
    ++step_index_;
  }

  int step_index() const noexcept { return step_index_; }
  const FlowUniPcSchedule& schedule() const noexcept { return sched_; }

 private:
  FlowUniPcSchedule sched_;
  std::array<std::vector<float>, 2> model_outputs_;
  std::vector<float> last_sample_;
  int step_index_ = 0;
  int this_order_ = 1;
  int lower_order_nums_ = 0;
};

}  // namespace h3::magi2
