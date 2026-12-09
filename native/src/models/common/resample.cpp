#include "models/common/resample.h"

#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace h3::media {

ResampledAudio resample_polyphase(const float* pcm, int count, int in_channels, int in_rate, int out_channels,
                                  int out_rate) {
  if (!pcm || count <= 0 || in_channels < 1 || out_channels < 1 || in_rate <= 0 || out_rate <= 0)
    throw std::invalid_argument("resample_polyphase: invalid audio parameters");

  const int gcd = std::gcd(in_rate, out_rate);
  const int orig = in_rate / gcd, neu = out_rate / gcd;
  constexpr float k_lowpass_width = 6.f, k_rolloff = 0.99f;
  const float base = float(std::min(orig, neu) * double(k_rolloff));
  const int width = int(std::ceil(double(k_lowpass_width) * orig / (double(std::min(orig, neu)) * k_rolloff)));
  const int taps = 2 * width + orig;
  constexpr float k_pi = std::numbers::pi_v<float>;

  std::vector<float> rows(std::size_t(neu) * taps);
  for (int i = 0; i < neu; ++i) {
    for (int j = 0; j < taps; ++j) {
      float t = float(-i) / float(neu) + float(j - width) / float(orig);
      t = std::clamp(t * base, -k_lowpass_width, k_lowpass_width);
      const float window = std::pow(std::cos(t * k_pi / k_lowpass_width / 2.f), 2.f);
      t *= k_pi;
      const float sinc = t == 0.f ? 1.f : std::sin(t) / t;
      rows[std::size_t(i) * taps + j] = sinc * (window * (base / float(orig)));
    }
  }

  ResampledAudio out;
  out.count = int(div_up(std::int64_t(neu) * count, orig));
  out.channels = out_channels;
  out.rate = out_rate;
  out.samples.resize(std::size_t(out_channels) * out.count);
  const double half_support = double(k_lowpass_width) * double(orig) / double(base);
  for (int s = 0; s < out_channels; ++s) {
    const int source = std::min(s, in_channels - 1);
    for (int o = 0; o < out.count; ++o) {
      const int group = o / neu;
      const int phase = o % neu;
      const float* row = &rows[std::size_t(phase) * taps];
      const double center = double(phase) * double(orig) / double(neu) + double(width);
      const std::int64_t base_at = std::int64_t(group) * orig - width;
      const int j_lo = std::max(0, std::max(int(std::floor(center - half_support)),
                                            int(std::max<std::int64_t>(0, -base_at))));
      const int j_hi = std::min(taps, std::min(int(std::ceil(center + half_support)) + 1,
                                               int(std::min<std::int64_t>(taps, std::int64_t(count) - base_at))));
      double sum = 0;
      for (int j = j_lo; j < j_hi; ++j) sum += double(row[j]) * pcm[(base_at + j) * in_channels + source];
      out.samples[std::size_t(s) * out.count + o] = float(sum);
    }
  }
  return out;
}

}
