#include "check.h"
#include "core/check.h"
#include "kernels/conv/conv.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <unordered_map>
#include <filesystem>

namespace {

using namespace h3;
using check::require;
using conv::Format;

constexpr double floor_margin = 1.05;  // FP32 accumulation flips a few FP16 roundings; the rest is the floor
constexpr std::uint64_t k_locked_hash_fp16_sm8x = 0x04953f89c0f690d0ull;
constexpr std::uint64_t k_locked_hash_fp16_sm121 = 0xace273aeebbb92b1ull;
constexpr std::uint64_t locked_hash_int8 = 0x9b9919a2ea384b9dull;

std::optional<std::uint64_t> locked_hash_fp16_for(int cc) {
  if (cc == 86 || cc == 89) return k_locked_hash_fp16_sm8x;
  if (cc == 121) return k_locked_hash_fp16_sm121;
  return std::nullopt;
}
constexpr int oracle_budget = 300'000'000;  // multiply-adds per case and oracle
constexpr int timing_runs = 7;

struct Case {
  std::string name, weight;
  int n, d, h, w, c, k, t, r, s, stride_t, stride_hw;
};

std::vector<Case> clip_cases() {
  const auto down = [](int level) { return "encoder.down." + std::to_string(level) + ".block."; };
  std::vector<Case> c = {
      {"conv_in", "encoder.conv_in", 1, 19, 258, 258, 3, 128, 3, 3, 3, 1, 1},
      {"level0", down(0) + "0.conv1", 1, 19, 258, 258, 128, 128, 3, 3, 3, 1, 1},
      {"down0", "encoder.down.0.downsample.conv", 1, 19, 257, 257, 128, 128, 3, 3, 3, 1, 2},
      {"level1_first", down(1) + "0.conv1", 1, 19, 130, 130, 128, 256, 3, 3, 3, 1, 1},
      {"level1_shortcut", down(1) + "0.nin_shortcut", 1, 17, 128, 128, 128, 256, 1, 1, 1, 1, 1},
      {"level1", down(1) + "1.conv1", 1, 19, 130, 130, 256, 256, 3, 3, 3, 1, 1},
      {"down1", "encoder.down.1.downsample.conv", 1, 19, 129, 129, 256, 256, 3, 3, 3, 2, 2},
      {"level2", down(2) + "0.conv1", 1, 11, 66, 66, 256, 256, 3, 3, 3, 1, 1},
      {"down2", "encoder.down.2.downsample.conv", 1, 11, 65, 65, 256, 256, 3, 3, 3, 2, 2},
      {"level3_first", down(3) + "0.conv1", 1, 7, 34, 34, 256, 512, 3, 3, 3, 1, 1},
      {"level3_shortcut", down(3) + "0.nin_shortcut", 1, 5, 32, 32, 256, 512, 1, 1, 1, 1, 1},
      {"level3", down(3) + "1.conv1", 1, 7, 34, 34, 512, 512, 3, 3, 3, 1, 1},
      {"down3", "encoder.down.3.downsample.conv", 1, 7, 33, 33, 512, 512, 3, 3, 3, 1, 2},
      {"level4", down(4) + "0.conv1", 1, 7, 18, 18, 512, 512, 3, 3, 3, 1, 1},
      {"level5_first", down(5) + "0.conv1", 1, 7, 18, 18, 512, 1024, 3, 3, 3, 1, 1},
      {"level5_shortcut", down(5) + "0.nin_shortcut", 1, 5, 16, 16, 512, 1024, 1, 1, 1, 1, 1},
      {"level5", down(5) + "1.conv1", 1, 7, 18, 18, 1024, 1024, 3, 3, 3, 1, 1},
      {"conv_out", "encoder.conv_out", 1, 7, 18, 18, 1024, 24, 3, 3, 3, 1, 1},
  };
  const std::size_t clips = c.size();
  for (std::size_t i = 0; i < clips; ++i) {  // the same shapes at n = 2 for levels 3-5, a single frame (1x3x3 taps) for the sheet
    if (c[i].h <= 34 && c[i].n == 1 && c[i].name != "conv_out") c.push_back({c[i].name + "@2", c[i].weight, 2, c[i].d, c[i].h, c[i].w, c[i].c, c[i].k, c[i].t, c[i].r, c[i].s, c[i].stride_t, c[i].stride_hw});
    if (c[i].t == 3) c.push_back({"sheet_" + c[i].name, c[i].weight, 1, 1, c[i].h, c[i].w, c[i].c, c[i].k, 1, c[i].r, c[i].s, 1, c[i].stride_hw});
  }
  std::sort(c.begin(), c.end(), [](const Case& a, const Case& b) { return double(a.n) * a.d * a.h * a.w * a.c < double(b.n) * b.d * b.h * b.w * b.c; });
  return c;
}


std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

double normal(std::uint64_t seed, std::uint64_t i) {
  const std::uint64_t a = mix(seed * 0x9E3779B97F4A7C15ull + 2 * i), b = mix(seed * 0x9E3779B97F4A7C15ull + 2 * i + 1);
  return std::sqrt(-2.0 * std::log((double(a >> 11) + 0.5) * 0x1p-53)) * std::cos(6.283185307179586 * double(b >> 11) * 0x1p-53);
}

template <class F>
void parallel_for(std::size_t count, F&& body) {
  const std::size_t threads = 16, chunk = (count + threads - 1) / threads;
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (std::size_t i = t * chunk; i < std::min(count, (t + 1) * chunk); ++i) body(i);
    });
  for (std::thread& thread : pool) thread.join();
}

std::vector<__half> normals(std::uint64_t seed, std::size_t count) {
  std::vector<__half> out(count);
  parallel_for(count, [&](std::size_t i) { out[i] = __float2half_rn(float(normal(seed, i))); });
  return out;
}

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
  std::vector<T> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

std::uint64_t fold(std::uint64_t hash, const std::vector<__half>& values) {
  const std::size_t words = values.size() / 4;
  const auto* data = reinterpret_cast<const std::uint64_t*>(values.data());
  for (std::size_t i = 0; i < words; ++i) hash = (hash ^ data[i]) * 1099511628211ull;
  return hash;
}


conv::Weight carve(Format format, void* block, int k, int t, int r, int s, int c) {
  const auto up = [](std::size_t n) { return (n + 15) / 16 * 16; };
  const std::size_t codes = std::size_t(k) * t * r * s * c * (format == Format::int8 ? 1 : 2);
  char* base = static_cast<char*>(block);
  conv::Weight w;
  w.codes = base;
  if (format == Format::int8) w.scale = reinterpret_cast<float*>(base + up(codes));
  w.bias = reinterpret_cast<float*>(base + up(codes) + (format == Format::int8 ? up(std::size_t(k) * 4) : 0));
  w.k = k, w.t = t, w.r = r, w.s = s, w.c = c;
  return w;
}

struct Host {
  Case c;
  int t_begin = 0, t = 0, z = 0, p = 0, q = 0;
  std::vector<__half> x, residual;             // NDHWC with the case's real channels; the residual is y's shape
  std::vector<float> w, bias;                  // KTRSC FP16 values, kept taps only
  std::vector<std::int8_t> w_code;             // the int8 weight codes this build must write
  std::vector<float> w_scale, x_scale;
  std::vector<std::int8_t> x_code;
  std::size_t rows() const { return std::size_t(c.n) * z * p * q; }
};

Host make_host(const Case& c, const Safetensors& file, std::uint64_t seed) {
  Host h{c};
  h.t_begin = (file.at(c.weight + ".weight").shape[2] == 3 && c.t == 1) ? 2 : 0;
  h.t = c.t, h.z = (c.d - c.t) / c.stride_t + 1, h.p = (c.h - c.r) / c.stride_hw + 1, h.q = (c.w - c.s) / c.stride_hw + 1;
  h.x = normals(seed, std::size_t(c.n) * c.d * c.h * c.w * c.c);
  h.residual = normals(seed + 1, h.rows() * c.k);

  const TensorView& view = file.at(c.weight + ".weight");
  const int t_all = int(view.shape[2]);
  const auto* stored = reinterpret_cast<const __half*>(view.data);
  const auto* stored_bias = reinterpret_cast<const __half*>(file.at(c.weight + ".bias").data);
  h.w.resize(std::size_t(c.k) * c.t * c.r * c.s * c.c), h.bias.resize(c.k), h.w_scale.resize(c.k), h.w_code.resize(h.w.size());
  const std::size_t per_channel = std::size_t(c.t) * c.r * c.s * c.c;
  for (int k = 0; k < c.k; ++k) {
    h.bias[k] = __half2float(stored_bias[k]);
    float largest = 0.f;
    for (int t = 0; t < c.t; ++t)
      for (int r = 0; r < c.r; ++r)
        for (int s = 0; s < c.s; ++s)
          for (int ci = 0; ci < c.c; ++ci) {
            const float v = __half2float(stored[((std::size_t(k) * c.c + ci) * t_all + h.t_begin + t) * c.r * c.s + r * c.s + s]);
            h.w[k * per_channel + ((std::size_t(t) * c.r + r) * c.s + s) * c.c + ci] = v;
            largest = std::max(largest, std::fabs(v));
          }
    h.w_scale[k] = largest / 127.f;
    for (std::size_t i = 0; i < per_channel; ++i)
      h.w_code[k * per_channel + i] = h.w_scale[k] > 0.f ? std::int8_t(std::rint(h.w[k * per_channel + i] / h.w_scale[k])) : 0;
  }

  const std::size_t per_item = std::size_t(c.d) * c.h * c.w * c.c;
  h.x_scale.resize(c.n), h.x_code.resize(h.x.size());
  for (int n = 0; n < c.n; ++n) {
    float largest = 0.f;
    for (std::size_t i = 0; i < per_item; ++i) largest = std::max(largest, std::fabs(__half2float(h.x[n * per_item + i])));
    h.x_scale[n] = largest / 127.f;
  }
  parallel_for(h.x.size(), [&](std::size_t i) { h.x_code[i] = std::int8_t(std::rint(__half2float(h.x[i]) / h.x_scale[i / per_item])); });
  return h;
}

std::vector<std::size_t> positions(const Host& h) {
  const std::size_t taps = std::size_t(h.c.t) * h.c.r * h.c.s * h.c.c;
  const std::size_t count = std::clamp<std::size_t>(oracle_budget / (std::size_t(h.c.k) * taps), 3, 48);
  std::vector<std::size_t> rows{0, h.rows() - 1};
  for (std::size_t i = 2; i < count; ++i) rows.push_back(mix(0xC0FFEE + i) % h.rows());
  return rows;
}

struct Oracle {
  std::vector<std::size_t> rows;
  std::vector<double> fp16, exact_int8;  // [rows.size(), k]
};

Oracle make_oracle(const Host& h, bool has_residual) {
  const Case& c = h.c;
  Oracle o;
  o.rows = positions(h);
  o.fp16.resize(o.rows.size() * c.k), o.exact_int8.resize(o.rows.size() * c.k);
  const std::size_t per_channel = std::size_t(c.t) * c.r * c.s * c.c;
  for (std::size_t index = 0; index < o.rows.size(); ++index) {
    std::size_t row = o.rows[index];
    const int q = int(row % h.q), p = int(row / h.q % h.p), z = int(row / h.q / h.p % h.z), n = int(row / h.q / h.p / h.z);
    std::vector<float> window(per_channel);
    std::vector<std::int8_t> window_code(per_channel);
    for (int t = 0; t < c.t; ++t)
      for (int r = 0; r < c.r; ++r)
        for (int s = 0; s < c.s; ++s) {
          const std::size_t at = ((((std::size_t(n) * c.d + z * c.stride_t + t) * c.h + p * c.stride_hw + r) * c.w) + q * c.stride_hw + s) * c.c;
          for (int ci = 0; ci < c.c; ++ci) {
            window[((std::size_t(t) * c.r + r) * c.s + s) * c.c + ci] = __half2float(h.x[at + ci]);
            window_code[((std::size_t(t) * c.r + r) * c.s + s) * c.c + ci] = h.x_code[at + ci];
          }
        }
    parallel_for(c.k, [&](std::size_t k) {
      double sum = 0;
      std::int64_t code_sum = 0;
      for (std::size_t i = 0; i < per_channel; ++i) {
        sum += double(window[i]) * double(h.w[k * per_channel + i]);
        code_sum += std::int64_t(window_code[i]) * h.w_code[k * per_channel + i];
      }
      const double residual = has_residual ? double(__half2float(h.residual[row * c.k + k])) : 0.0;
      o.fp16[index * c.k + k] = sum + h.bias[k] + residual;
      o.exact_int8[index * c.k + k] = double(code_sum) * double(h.x_scale[n]) * double(h.w_scale[k]) + h.bias[k] + residual;
    });
  }
  return o;
}

struct Error {
  double ours = 0, floor = 0, norm = 0;
  void add(double got, double want) {
    const double rounded = double(__half2float(__float2half_rn(float(want))));
    ours += (got - want) * (got - want), floor += (rounded - want) * (rounded - want), norm += want * want;
  }
  double rel() const { return std::sqrt(ours / norm); }
  double rel_floor() const { return std::sqrt(floor / norm); }
};

Error compare(const Host& h, const Oracle& o, const std::vector<double>& want, const std::vector<__half>& got) {
  Error error;
  for (std::size_t index = 0; index < o.rows.size(); ++index)
    for (int k = 0; k < h.c.k; ++k) error.add(double(__half2float(got[o.rows[index] * h.c.k + k])), want[index * h.c.k + k]);
  return error;
}


template <class T>
std::vector<T> pad_channels(const std::vector<T>& x, int c, int padded) {
  if (padded == c) return x;
  std::vector<T> out(x.size() / c * padded, T{});
  for (std::size_t i = 0; i < x.size() / c; ++i) std::memcpy(&out[i * padded], &x[i * c], std::size_t(c) * sizeof(T));
  return out;
}

namespace {
std::unordered_map<std::string, double> load_reference_errors() {
  std::vector<std::filesystem::path> candidates;
  if (const char* env = std::getenv("H3_CONV_REF_JSON")) candidates.emplace_back(env);
  candidates.emplace_back("results/R3-VAE/conv-reference-errors.json");
  candidates.emplace_back("../../results/R3-VAE/conv-reference-errors.json");
  candidates.emplace_back("../../../results/R3-VAE/conv-reference-errors.json");
  std::unordered_map<std::string, double> out;
  for (const auto& p : candidates) {
    if (!std::filesystem::exists(p)) continue;
    std::ifstream in(p);
    const auto j = nlohmann::json::parse(in);
    const auto& rows = j.contains("rows") ? j.at("rows") : j;
    for (const auto& [k, v] : rows.items()) {
      if (v.contains("rel_l2")) out[k] = v.at("rel_l2").get<double>();
    }
    std::printf("reference errors: read %zu entries from %s\n", out.size(), p.c_str());
    return out;
  }
  std::printf("reference errors: none yet (using FP64 rounding floor * %.2f)\n", floor_margin);
  return out;
}

std::filesystem::path find_checkpoint() {
  if (const std::string env = h3::os::env_var("H3_VAE_CHECKPOINT"); !env.empty()) return env;
  return check::models_dir() / "vae/minimax_h3_video_vae_fp16.safetensors";
}
}  // namespace

struct Result {
  std::string name, format;
  double rel, rel_floor, rel_vs_fp16 = 0, ms, ms_min, ms_max, tflops;
};

Result run(const Case& c, const Host& h, const Oracle& with, const Oracle& without, Format format, const Safetensors& file,
           const std::unordered_map<std::string, double>& ref_errors, std::uint64_t& hash) {
  const bool is_int8 = format == Format::int8;
  const int padded = c.c == 3 ? (is_int8 ? 16 : 8) : c.c;
  const std::string tag = c.name + (is_int8 ? " int8" : " fp16");
  const TensorView& view = file.at(c.weight + ".weight");

  const int t_all = int(view.shape[2]), channels = int(view.shape[1]);
  const test_gpu::DeviceBuf<__half> d_stored(std::vector<__half>(
      reinterpret_cast<const __half*>(view.data),
      reinterpret_cast<const __half*>(view.data) + std::size_t(c.k) * channels * t_all * c.r * c.s));
  const test_gpu::DeviceBuf<__half> d_bias(std::vector<__half>(
      reinterpret_cast<const __half*>(file.at(c.weight + ".bias").data),
      reinterpret_cast<const __half*>(file.at(c.weight + ".bias").data) + c.k));
  test_gpu::DeviceBuf<std::byte> block(conv::weight_bytes(format, c.k, c.t, c.r, c.s, padded));
  const conv::Weight w = carve(format, block.ptr, c.k, c.t, c.r, c.s, padded);
  conv::prepare_weight(format, d_stored.ptr, d_bias.ptr, c.k, c.c, t_all, c.r, c.s, h.t_begin, w, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (is_int8) {
    const auto codes = download<std::int8_t>(w.codes, std::size_t(c.k) * c.t * c.r * c.s * padded);
    const auto scale = download<float>(w.scale, c.k);
    for (int k = 0; k < c.k; ++k) require(scale[k] == h.w_scale[k], tag + ": weight scale of channel " + std::to_string(k));
    for (std::size_t tap = 0; tap < std::size_t(c.k) * c.t * c.r * c.s; ++tap)
      for (int ci = 0; ci < padded; ++ci)
        require(codes[tap * padded + ci] == (ci < c.c ? h.w_code[tap * c.c + ci] : 0), tag + ": weight codes");
  }
  const auto bias = download<float>(w.bias, c.k);
  for (int k = 0; k < c.k; ++k) require(bias[k] == h.bias[k], tag + ": bias");

  conv::Input x;
  x.shape = {c.n, c.d, c.h, c.w, padded};
  test_gpu::DeviceBuf<std::int8_t> d_x_i8;
  test_gpu::DeviceBuf<__half> d_x_f16;
  test_gpu::DeviceBuf<float> d_x_scale;
  if (is_int8) {
    d_x_i8 = test_gpu::DeviceBuf<std::int8_t>(pad_channels(h.x_code, c.c, padded));
    d_x_scale = test_gpu::DeviceBuf<float>(h.x_scale);
    x.codes = d_x_i8.ptr;
    x.scale = d_x_scale.ptr;
  } else {
    d_x_f16 = test_gpu::DeviceBuf<__half>(pad_channels(h.x, c.c, padded));
    x.codes = d_x_f16.ptr;
  }
  const test_gpu::DeviceBuf<__half> d_residual(h.residual);
  const std::size_t outputs = h.rows() * c.k;
  test_gpu::DeviceBuf<__half> d_y(outputs);

  Result result{c.name, is_int8 ? "int8" : "fp16"};
  for (const bool has_residual : {false, true}) {
    d_y.fill_byte(0xFF);
    conv::convolve(conv::Path::base, format, x, w, c.stride_t, c.stride_hw, has_residual ? d_residual.ptr : nullptr, d_y.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_y.download();
    if (!has_residual) hash = fold(hash, got);
    const Oracle& oracle = has_residual ? with : without;
    const Error own = compare(h, oracle, is_int8 ? oracle.exact_int8 : oracle.fp16, got);
    double ref_bar = 0.0;
    if (!is_int8 && !has_residual && c.n == 1) {
      const std::string key = (c.name.rfind("sheet_", 0) == 0 ? "sheet." + c.name.substr(6) : "guide." + c.name);
      if (const auto it = ref_errors.find(key); it != ref_errors.end()) ref_bar = it->second;
      else if (c.name == "conv_out" || c.name == "sheet_conv_out") {
        const std::string fkey = (c.name.rfind("sheet_", 0) == 0 ? "sheet.conv_out_folded" : "guide.conv_out_folded");
        if (const auto fit = ref_errors.find(fkey); fit != ref_errors.end()) ref_bar = fit->second;
      }
    }
    if (ref_bar > 0.0)
      std::printf("  %-26s %s rel L2 %.3e  rounding floor %.3e  ratio %.4f  ref %.3e\n", tag.c_str(), has_residual ? "+res" : "    ", own.rel(), own.rel_floor(), own.rel() / own.rel_floor(), ref_bar);
    else
      std::printf("  %-26s %s rel L2 %.3e  rounding floor %.3e  ratio %.4f\n", tag.c_str(), has_residual ? "+res" : "    ", own.rel(), own.rel_floor(), own.rel() / own.rel_floor());
    require(own.ours <= own.floor * floor_margin * floor_margin, tag + (has_residual ? " with residual" : "") + ": over the rounding floor");
    if (ref_bar > 0.0) require(own.rel() <= std::max(ref_bar, own.rel_floor() * floor_margin), tag + ": over the reference bar");
    if (!has_residual) {
      result.rel = own.rel(), result.rel_floor = own.rel_floor();
      if (is_int8) result.rel_vs_fp16 = compare(h, oracle, oracle.fp16, got).rel();
    }
  }

  std::vector<float> ms;
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin)), CUDA_CHECK(cudaEventCreate(&end));
  for (int run = -2; run < timing_runs; ++run) {
    CUDA_CHECK(cudaEventRecord(begin));
    conv::convolve(conv::Path::base, format, x, w, c.stride_t, c.stride_hw, nullptr, d_y.ptr, nullptr);
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    if (run >= 0) ms.push_back(elapsed);
  }
  std::sort(ms.begin(), ms.end());
  result.ms = ms[ms.size() / 2], result.ms_min = ms.front(), result.ms_max = ms.back();
  result.tflops = 2.0 * h.rows() * c.k * c.t * c.r * c.s * padded / (result.ms * 1e-3) * 1e-12;
  std::printf("  %-26s %.3f ms (%.3f-%.3f)  %.1f TFLOPS\n", tag.c_str(), result.ms, result.ms_min, result.ms_max, result.tflops);

  CUDA_CHECK(cudaEventDestroy(begin)), CUDA_CHECK(cudaEventDestroy(end));
  return result;
}

}  // namespace

int main() {
  return test_gpu::run("kernels_conv_convolve", [] {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major * 10 + prop.minor < 75) throw check::Skip{"needs compute capability 7.5"};
    const std::filesystem::path path = find_checkpoint();
    if (!std::filesystem::exists(path)) throw check::Skip{"no video VAE at " + path.string()};
    const Safetensors file(path);
    const auto ref_errors = load_reference_errors();

    const __half dummy{};
    conv::Input bad_in{&dummy, nullptr, {1, 3, 3, 3, 8}};
    conv::Weight bad_w{nullptr, nullptr, nullptr, 16, 3, 3, 3, 16};
    require(!check::error_of([&] { conv::convolve(conv::Path::base, Format::fp16, bad_in, bad_w, 1, 1, nullptr, const_cast<__half*>(&dummy), nullptr); }).empty(),
            "mismatched input/weight channels must throw");
    require(!check::error_of([&] { conv::prepare_weight(Format::fp16, &dummy, &dummy, 16, 3, 3, 3, 3, 3, bad_w, nullptr); }).empty(),
            "out-of-range t_begin must throw");

    std::vector<Result> results;
    std::uint64_t hash_fp16 = 14695981039346656037ull, hash_int8 = 14695981039346656037ull;
    std::printf("%s, %d SMs\n", prop.name, prop.multiProcessorCount);
    for (const Case& c : clip_cases()) {
      std::printf("%s: n=%d %dx%dx%dx%d -> k=%d, taps %dx%dx%d, stride %d,%d\n", c.name.c_str(), c.n, c.d, c.h, c.w, c.c, c.k, c.t, c.r, c.s, c.stride_t, c.stride_hw);
      const Host h = make_host(c, file, 1000 + std::hash<std::string>{}(c.name) % 1000);
      const Oracle without = make_oracle(h, false), with = make_oracle(h, true);
      results.push_back(run(c, h, with, without, Format::fp16, file, ref_errors, hash_fp16));
      results.push_back(run(c, h, with, without, Format::int8, file, ref_errors, hash_int8));
    }

    if (const char* out = std::getenv("H3_CONV_JSON")) {
      nlohmann::json json = nlohmann::json::array();
      const std::vector<Case> all = clip_cases();
      for (const Result& r : results) {
        const Case& c = *std::find_if(all.begin(), all.end(), [&](const Case& a) { return a.name == r.name; });
        json.push_back({{"n", c.n}, {"d", c.d}, {"h", c.h}, {"w", c.w}, {"c", c.c == 3 ? (r.format == "int8" ? 16 : 8) : c.c}, {"k", c.k},
                        {"t", c.t}, {"r", c.r}, {"s", c.s}, {"stride_t", c.stride_t}, {"stride_hw", c.stride_hw}, {"name", r.name}, {"format", r.format}, {"rel_l2", r.rel}, {"rounding_floor", r.rel_floor},
                        {"rel_l2_vs_fp16_values", r.rel_vs_fp16}, {"ms", r.ms}, {"ms_min", r.ms_min}, {"ms_max", r.ms_max}, {"tflops", r.tflops}});
      }
      std::ofstream(out) << json.dump(1) << "\n";
    }
    const int cc = prop.major * 10 + prop.minor;
    std::printf("hash fp16 0x%016llx  int8 0x%016llx\n", (unsigned long long)hash_fp16, (unsigned long long)hash_int8);
    require(hash_int8 == locked_hash_int8, "the int8 outputs' hash is not the locked one");
    if (const auto expected = locked_hash_fp16_for(cc))
      require(hash_fp16 == *expected, "the fp16 outputs' hash is not the locked one");
  });
}
