#pragma once

#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/ring.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace test_gpu {

using Rng = oracle::Random;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t sz(int rows, int cols) noexcept { return sz(rows) * sz(cols); }

inline void require_cuda() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) throw check::Skip{"no CUDA device"};
}

template <class Fn>
inline int run(const char* name, Fn&& fn) {
  return check::run(name, [&] {
    require_cuda();
    fn();
  });
}

struct VramScope {
  bool discrete = false;
  std::size_t pins0 = 0, free0 = 0;

  VramScope() : pins0(h3::Pinned::total_pinned_bytes()) {
    int dev = 0, integrated = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
    discrete = (integrated == 0);
    std::size_t total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  }

  void check_clean(const char* label) const {
    check::require(h3::Pinned::total_pinned_bytes() == pins0, std::string(label) + ": pinned bytes leaked");
    if (!discrete) return;
    std::size_t free_now = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_now, &total));
    check::require(free_now + (std::size_t(4) << 20) >= free0, std::string(label) + ": VRAM leaked");
  }
};

template <class T>
inline std::vector<T> download_vec(const void* dev_ptr, std::size_t count, cudaStream_t stream = 0) {
  std::vector<T> host(count);
  if (count == 0) return host;
  if (stream == 0) {
    CUDA_CHECK(cudaMemcpy(host.data(), dev_ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  } else {
    CUDA_CHECK(cudaMemcpyAsync(host.data(), dev_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return host;
}

template <class T>
inline void upload_vec(void* dev_ptr, const T* src, std::size_t count, cudaStream_t stream = 0) {
  if (count == 0) return;
  if (stream == 0) CUDA_CHECK(cudaMemcpy(dev_ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
  else CUDA_CHECK(cudaMemcpyAsync(dev_ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <class T>
inline void upload_vec(void* dev_ptr, const std::vector<T>& host, cudaStream_t stream = 0) {
  upload_vec(dev_ptr, host.data(), host.size(), stream);
}

template <class T>
struct DeviceBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  DeviceBuf() = default;
  explicit DeviceBuf(std::size_t n) : count(n) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  explicit DeviceBuf(const std::vector<T>& host) : DeviceBuf(host.size()) { upload(host); }
  ~DeviceBuf() noexcept {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), count(std::exchange(o.count, 0)) {}
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFree(ptr);
      ptr = std::exchange(o.ptr, nullptr);
      count = std::exchange(o.count, 0);
    }
    return *this;
  }

  std::size_t bytes() const noexcept { return count * sizeof(T); }
  void fill_byte(int value, cudaStream_t stream = 0) {
    if (count == 0) return;
    if (stream == 0) CUDA_CHECK(cudaMemset(ptr, value, bytes()));
    else CUDA_CHECK(cudaMemsetAsync(ptr, value, bytes(), stream));
  }
  void zero(cudaStream_t stream = 0) { fill_byte(0, stream); }
  void upload(const T* src, std::size_t n, cudaStream_t stream = 0) { upload_vec(ptr, src, n, stream); }
  void upload(const std::vector<T>& host, cudaStream_t stream = 0) { upload_vec(ptr, host, stream); }
  std::vector<T> download(std::size_t n, cudaStream_t stream = 0) const { return download_vec<T>(ptr, n, stream); }
  std::vector<T> download(cudaStream_t stream = 0) const { return download_vec<T>(ptr, count, stream); }
};

template <class Fn>
inline double bench_ms(Fn&& fn, int warmup = 5, int iters = 20, cudaStream_t stream = 0) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto t0 = h3::gpu::Event::create(0), t1 = h3::gpu::Event::create(0);
  t0.record(stream);
  for (int i = 0; i < iters; ++i) fn();
  t1.record(stream);
  t1.sync();
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
  return static_cast<double>(ms) / static_cast<double>(iters);
}

inline double gaussian4(Rng& rng) {
  return (rng.uniform() + rng.uniform() + rng.uniform() + rng.uniform() - 2.0) * std::sqrt(3.0);
}

template <class T>
inline std::vector<T> rand_vec(Rng& rng, std::size_t n, double scale = 1.0, double bias = 0.0, bool use_g4 = false) {
  std::vector<T> out(n);
  for (T& v : out) {
    const float f = static_cast<float>(bias + scale * (use_g4 ? gaussian4(rng) : rng.gaussian()));
    if constexpr (std::is_same_v<T, __nv_bfloat16>) v = __float2bfloat16_rn(f);
    else v = static_cast<T>(f);
  }
  return out;
}

inline std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, double scale = 1.0, double bias = 0.0) {
  return rand_vec<__nv_bfloat16>(rng, n, scale, bias, false);
}
inline std::vector<__nv_bfloat16> rand_bf16_g4(Rng& rng, std::size_t n, double scale = 1.0, double bias = 0.0) {
  return rand_vec<__nv_bfloat16>(rng, n, scale, bias, true);
}
inline std::vector<float> rand_f32(Rng& rng, std::size_t n, double scale = 1.0, double bias = 0.0) {
  return rand_vec<float>(rng, n, scale, bias, false);
}
inline std::vector<float> rand_f32_g4(Rng& rng, std::size_t n, double scale = 1.0, double bias = 0.0) {
  return rand_vec<float>(rng, n, scale, bias, true);
}

inline std::vector<float> rand_uniform_f32(Rng& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (float& f : out) f = static_cast<float>(scale * (2.0 * rng.uniform() - 1.0));
  return out;
}

inline std::vector<__nv_bfloat16> rand_outlier_rows(Rng& rng, int rows, int cols, double base, int zero_row, bool use_g4) {
  std::vector<__nv_bfloat16> x(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    const double size = (r == zero_row) ? 0.0 : base * (0.1 + 3.0 * rng.uniform());
    for (int c = 0; c < cols; ++c) {
      const double g = use_g4 ? gaussian4(rng) : rng.gaussian();
      x[sz(r, cols) + sz(c)] = __float2bfloat16_rn(static_cast<float>(size * g * (c % 97 == 5 ? 15.0 : 1.0)));
    }
  }
  return x;
}

inline std::vector<h3::norm::Range> rand_ranges(Rng& rng, int rows, int tables) {
  std::vector<h3::norm::Range> out;
  for (int begin = 0; begin < rows;) {
    const int end = std::min(rows, begin + 1 + static_cast<int>(rng.uniform() * static_cast<double>(rows) / 3.0));
    out.push_back({begin, end, static_cast<int>(rng.uniform() * static_cast<double>(tables))});
    begin = end;
  }
  return out;
}

inline std::vector<float> to_f32(const std::vector<__nv_bfloat16>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(src[i]);
  return out;
}

inline std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& src) {
  std::vector<__nv_bfloat16> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(src[i]);
  return out;
}

inline std::vector<double> to_f64(const __nv_bfloat16* src, std::size_t n) {
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(__bfloat162float(src[i]));
  return out;
}

inline std::vector<__nv_bfloat16> channel_rms_bf16(const std::vector<float>& x, int rows, int cols, float floor_val = 0.0f) {
  std::vector<__nv_bfloat16> rms(sz(cols));
  for (int c = 0; c < cols; ++c) {
    double sum_sq = 0.0;
    for (int r = 0; r < rows; ++r) {
      const double v = static_cast<double>(x[sz(r, cols) + sz(c)]);
      sum_sq += v * v;
    }
    rms[sz(c)] = __float2bfloat16_rn(std::max(static_cast<float>(std::sqrt(sum_sq / static_cast<double>(rows))), floor_val));
  }
  return rms;
}

struct Parity {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double rms_ratio = 1.0;
  double cosine = 1.0;
};

using check::scalar_f64;

template <class Got, class Ref>
inline Parity compare_parity(const Got* got, const Ref* ref, std::size_t n, bool check_finite = false) {
  double err2 = 0.0, got2 = 0.0, ref2 = 0.0, dot = 0.0, max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double g = check::scalar_f64(got[i]), r = check::scalar_f64(ref[i]);
    if (check_finite) check::require(std::isfinite(g), "non-finite output at index " + std::to_string(i));
    const double d = g - r;
    err2 += d * d;
    got2 += g * g;
    ref2 += r * r;
    dot += g * r;
    max_abs = std::max(max_abs, std::fabs(d));
  }
  const double ratio =
      ref2 > 1e-24 ? std::sqrt(got2 / ref2) : (got2 <= 1e-24 ? 1.0 : std::numeric_limits<double>::infinity());
  const double denom = std::sqrt(got2 * ref2);
  const double cosine = (denom > 1e-30) ? (dot / denom) : ((err2 == 0.0) ? 1.0 : 0.0);
  return {max_abs, std::sqrt(err2 / std::max(ref2, 1e-24)), ratio, cosine};
}

template <class Got, class Ref>
inline double rel_l2(const Got* got, const Ref* ref, std::size_t n, bool check_finite = false) {
  return compare_parity(got, ref, n, check_finite).rel_l2;
}

template <class Got, class Ref>
inline double rel_l2(const std::vector<Got>& got, const std::vector<Ref>& ref, bool check_finite = false) {
  return compare_parity(got.data(), ref.data(), ref.size(), check_finite).rel_l2;
}

inline std::size_t count_diff_bytes(const void* a, const void* b, std::size_t bytes) {
  const auto* pa = static_cast<const std::uint8_t*>(a);
  const auto* pb = static_cast<const std::uint8_t*>(b);
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < bytes; ++i) diffs += static_cast<std::size_t>(pa[i] != pb[i]);
  return diffs;
}

template <class T>
inline std::size_t count_diffs(const std::vector<T>& a, const std::vector<T>& b) {
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < a.size(); ++i) diffs += static_cast<std::size_t>(a[i] != b[i]);
  return diffs;
}

inline void require_untouched_rows(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& init,
                                   int total_rows, int skip_begin, int skip_rows, int cols, const char* what) {
  for (int r = 0; r < total_rows; ++r) {
    if (r >= skip_begin && r < skip_begin + skip_rows) continue;
    const std::size_t off = sz(r, cols);
    check::require(std::memcmp(got.data() + off, init.data() + off, sz(cols) * sizeof(__nv_bfloat16)) == 0,
                   std::string(what) + " modified untouched row " + std::to_string(r));
  }
}

struct Fnv1a64 {
  std::uint64_t value = 0xcbf29ce484222325ull;
  Fnv1a64() = default;
  explicit Fnv1a64(std::uint64_t seed) : value(seed) {}
  void add(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) value = (value ^ p[i]) * 0x100000001b3ull;
  }
  template <class T>
  void add(const std::vector<T>& v) {
    add(v.data(), v.size() * sizeof(T));
  }
};

inline double silu(double x) { return x / (1.0 + std::exp(-x)); }

inline void hadamard_f64(double* x, int n) {
  for (int step = 1; step < n; step <<= 1) {
    for (int i = 0; i < n; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const double a = x[i + j], b = x[i + j + step];
        x[i + j] = a + b;
        x[i + j + step] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(static_cast<double>(n));
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

inline int unpack_s4(std::uint8_t byte, int odd, bool break_sign = false) {
  const int nib = odd ? ((byte >> 4) & 0xF) : (byte & 0xF);
  return break_sign ? nib : (nib >= 8 ? (nib - 16) : nib);
}

inline std::vector<double> swiglu_host(const __nv_bfloat16* dual, int rows, int half) {
  const std::size_t h = sz(half), full = 2u * h;
  std::vector<double> out(sz(rows) * h);
  for (int r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < h; ++c)
      out[sz(r) * h + c] = silu(scalar_f64(dual[sz(r) * full + c])) * scalar_f64(dual[sz(r) * full + h + c]);
  return out;
}

template <class X, class W>
inline std::vector<double> gemm_ref_f64(const X* x, const W* w, int m, int n, int k) {
  const std::size_t ks = sz(k), ns = sz(n);
  std::vector<double> out(sz(m) * ns, 0.0);
  for (int mi = 0; mi < m; ++mi)
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (std::size_t c = 0; c < ks; ++c) acc += scalar_f64(x[sz(mi) * ks + c]) * scalar_f64(w[sz(ni) * ks + c]);
      out[sz(mi) * ns + sz(ni)] = acc;
    }
  return out;
}

inline int find_mod_host(const std::vector<h3::norm::Range>& ranges, int row) {
  int mod = 0;
  for (const h3::norm::Range& r : ranges)
    if (row >= r.begin && row < r.end) mod = r.mod;
  return mod;
}

inline std::vector<float> rmsnorm_adaln_host(const std::vector<__nv_bfloat16>& x_init, int begin, int rows, int cols,
                                             const std::vector<__nv_bfloat16>& w_norm, float eps,
                                             const std::vector<float>& shift_h, const std::vector<float>& scale_h,
                                             int stride, const std::vector<h3::norm::Range>& ranges,
                                             const std::vector<__nv_bfloat16>* y_res = nullptr,
                                             const std::vector<float>* gate_h = nullptr,
                                             std::vector<double>* x_res_ref = nullptr) {
  const std::size_t cs = sz(cols), ss = sz(stride);
  std::vector<float> out(sz(rows) * cs);
  if (x_res_ref) x_res_ref->resize(sz(rows) * cs);
  std::vector<double> hv(cs);
  for (int r = 0; r < rows; ++r) {
    const int row = begin + r;
    const std::size_t mod_off = sz(find_mod_host(ranges, row)) * ss, row_off = sz(row) * cs, out_off = sz(r) * cs;
    double sum_sq = 0.0;
    for (std::size_t c = 0; c < cs; ++c) {
      double v = scalar_f64(x_init[row_off + c]);
      if (y_res && gate_h) {
        v = scalar_f64(__float2bfloat16_rn(static_cast<float>(v + scalar_f64((*y_res)[row_off + c]) * (*gate_h)[mod_off + c])));
        if (x_res_ref) (*x_res_ref)[out_off + c] = v;
      }
      hv[c] = v;
      sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(cols) + static_cast<double>(eps));
    for (std::size_t c = 0; c < cs; ++c)
      out[out_off + c] = __bfloat162float(__float2bfloat16_rn(
          static_cast<float>(hv[c] * inv_rms * scalar_f64(w_norm[c]) * (1.0 + scale_h[mod_off + c]) + shift_h[mod_off + c])));
  }
  return out;
}

inline std::vector<double> gate_residual_host(const std::vector<__nv_bfloat16>& h_init, const std::vector<double>& y_ref,
                                              const std::vector<float>& table_h, int stride,
                                              const std::vector<h3::norm::Range>& ranges, int begin, int rows, int cols) {
  const std::size_t cs = sz(cols), ss = sz(stride);
  std::vector<double> out(sz(rows) * cs);
  for (int r = 0; r < rows; ++r) {
    const int h_row = begin + r;
    const std::size_t mod_off = sz(find_mod_host(ranges, h_row)) * ss;
    for (std::size_t c = 0; c < cs; ++c) {
      const std::size_t idx = sz(r) * cs + c;
      out[idx] = scalar_f64(h_init[sz(h_row) * cs + c]) + y_ref[idx] * static_cast<double>(table_h[mod_off + c]);
    }
  }
  return out;
}

struct Int8DeviceWeight {
  DeviceBuf<std::uint8_t> mem;
  DeviceBuf<__nv_bfloat16> bias_dev;
  std::size_t codes_bytes = 0;
  h3::linear::Weight view{};

  Int8DeviceWeight(const std::vector<float>& w_host, int rows, int cols,
                   const std::vector<__nv_bfloat16>& bias_host = {})
      : mem(h3::linear::weight_bytes(h3::linear::Format::int8, rows, cols)),
        bias_dev(bias_host),
        codes_bytes((sz(rows, cols) + 255u) / 256u * 256u) {
    const DeviceBuf<float> w_fp32(w_host);
    view = {.codes = mem.ptr, .scale = reinterpret_cast<float*>(mem.ptr + codes_bytes),
            .bias = bias_host.empty() ? nullptr : bias_dev.ptr, .rows = rows, .cols = cols};
    h3::linear::quantize_weight(h3::linear::Format::int8, w_fp32.ptr, std::nullopt, view, 0);
  }
};

struct Int4HostWeight {
  int n = 0, k = 0, rank = 0, grp = 0;
  std::vector<std::uint8_t> q_weight;
  std::vector<__half> w_scale_nk;
  std::vector<__nv_bfloat16> lora_up, lora_down, smooth_scale, bias;
};

inline Int4HostWeight make_int4_weight(Rng& rng, int n, int k, int rank, int grp, bool with_bias = false,
                                       bool sequential_nibbles = false, double scale_lo = 0.005,
                                       double scale_span = 0.03, double lora_std = 0.08, double bias_std = 0.2) {
  Int4HostWeight w{n, k, rank, grp, std::vector<std::uint8_t>(sz(n, k / 2)), std::vector<__half>(sz(n, k / grp)),
                   rand_bf16_g4(rng, sz(n, rank), lora_std), rand_bf16_g4(rng, sz(rank, k), lora_std),
                   std::vector<__nv_bfloat16>(sz(k)), with_bias ? rand_bf16_g4(rng, sz(n), bias_std) : std::vector<__nv_bfloat16>{}};
  for (std::size_t i = 0; i < w.q_weight.size(); ++i) {
    const int lo = sequential_nibbles ? static_cast<int>((2u * i) & 0xFu) : ((static_cast<int>(std::floor(rng.uniform() * 16.0)) - 8) & 0xF);
    const int hi = sequential_nibbles ? static_cast<int>((2u * i + 1u) & 0xFu) : ((static_cast<int>(std::floor(rng.uniform() * 16.0)) - 8) & 0xF);
    w.q_weight[i] = static_cast<std::uint8_t>(lo | (hi << 4));
  }
  for (auto& s : w.w_scale_nk) s = __float2half_rn(static_cast<float>(scale_lo + scale_span * rng.uniform()));
  for (auto& v : w.smooth_scale) v = __float2bfloat16_rn(static_cast<float>(0.5 + 1.5 * rng.uniform()));
  return w;
}

struct Int4DeviceWeight {
  DeviceBuf<std::uint8_t> mem;
  DeviceBuf<__nv_bfloat16> bias_dev;
  h3::linear::Weight view{};

  explicit Int4DeviceWeight(const Int4HostWeight& h)
      : mem(h3::linear::int4::weight_bytes(h.n, h.k, h.rank, h.grp)), bias_dev(h.bias) {
    view = h3::linear::int4::place_weight(mem.ptr, h.n, h.k, h.rank, h.grp);
    upload_vec(const_cast<void*>(view.codes), h.q_weight);
    if (h.rank > 0) upload_vec(const_cast<__nv_bfloat16*>(view.lora_up), h.lora_up);
    const DeviceBuf<__half> ws_tmp(h.w_scale_nk);
    const DeviceBuf<__nv_bfloat16> ld_tmp(h.lora_down), sm_tmp(h.smooth_scale);
    h3::linear::int4::prepare_weight(ws_tmp.ptr, h.rank > 0 ? ld_tmp.ptr : nullptr, sm_tmp.ptr, view, 0);
    if (!h.bias.empty()) view.bias = bias_dev.ptr;
    CUDA_CHECK(cudaDeviceSynchronize());
  }
};

inline std::size_t int4_coded_bytes(h3::linear::Path path, int m, int k, int rank, int grp) {
  return path == h3::linear::Path::w4a8 ? h3::linear::w4a8::coded_bytes(h3::linear::Input::plain, m, k, rank, grp)
                                        : h3::linear::int4::coded_bytes(h3::linear::Input::plain, m, k, rank, grp);
}

inline std::vector<double> oracle_row_int4(const __nv_bfloat16* x_row, const Int4HostWeight& hw, h3::linear::Path path,
                                           bool break_nibble = false) {
  const int n = hw.n, k = hw.k, rank = hw.rank, grp = hw.grp, groups = k / grp;
  const bool is_w4a8 = (path == h3::linear::Path::w4a8);
  std::vector<double> xs(sz(k)), sx(sz(groups)), blk(sz(grp)), t(sz(rank), 0.0), out(sz(n), 0.0);
  std::vector<int> qx(sz(k));
  for (int c = 0; c < k; ++c) xs[sz(c)] = scalar_f64(x_row[c]) / scalar_f64(hw.smooth_scale[sz(c)]);
  for (int g = 0; g < groups; ++g) {
    for (int j = 0; j < grp; ++j) blk[sz(j)] = xs[sz(g * grp + j)];
    hadamard_f64(blk.data(), grp);
    double pmax = 0.0, nmax = 0.0;
    for (int j = 0; j < grp; ++j) {
      pmax = std::max(pmax, blk[sz(j)]);
      nmax = std::max(nmax, -blk[sz(j)]);
    }
    const double s_raw = std::clamp(is_w4a8 ? (std::max(pmax, nmax) / 127.0) : std::max(pmax / 7.0, nmax / 8.0), 1e-7, 65504.0);
    sx[sz(g)] = scalar_f64(__float2half_rn(static_cast<float>(s_raw)));
    const long q_lo = is_w4a8 ? -127L : -8L, q_hi = is_w4a8 ? 127L : 7L;
    for (int j = 0; j < grp; ++j) qx[sz(g * grp + j)] = static_cast<int>(std::clamp(std::lrint(blk[sz(j)] / sx[sz(g)]), q_lo, q_hi));
  }
  for (int r = 0; r < rank; ++r) {
    double acc = 0.0;
    for (int c = 0; c < k; ++c) {
      const std::size_t idx = sz(r, k) + sz(c);
      acc += is_w4a8 ? scalar_f64(x_row[c]) * scalar_f64(__float2bfloat16_rn(__bfloat162float(hw.lora_down[idx]) / __bfloat162float(hw.smooth_scale[sz(c)])))
                     : scalar_f64(__float2bfloat16_rn(static_cast<float>(xs[sz(c)]))) * scalar_f64(hw.lora_down[idx]);
    }
    t[sz(r)] = scalar_f64(__float2bfloat16_rn(static_cast<float>(acc)));
  }
  for (int row = 0; row < n; ++row) {
    double y_q = 0.0, y_svd = 0.0;
    const std::uint8_t* qw_row = hw.q_weight.data() + sz(row, k / 2);
    const __half* sw_row = hw.w_scale_nk.data() + sz(row, groups);
    for (int g = 0; g < groups; ++g) {
      std::int32_t dot = 0;
      for (int j = 0; j < grp; ++j) {
        const int col = g * grp + j;
        dot += qx[sz(col)] * unpack_s4(qw_row[col >> 1], col & 1, break_nibble);
      }
      y_q += static_cast<double>(dot) * sx[sz(g)] * scalar_f64(sw_row[g]);
    }
    for (int r = 0; r < rank; ++r) y_svd += t[sz(r)] * scalar_f64(hw.lora_up[sz(row, rank) + sz(r)]);
    out[sz(row)] = y_q + y_svd + (hw.bias.empty() ? 0.0 : scalar_f64(hw.bias[sz(row)]));
  }
  return out;
}

inline double run_int4_oracle(const Int4HostWeight& hw, const std::vector<__nv_bfloat16>& x_host, int m,
                              h3::linear::Path path, const std::vector<int>& sample_rows, bool break_lora = false,
                              bool break_nibble = false) {
  const Int4DeviceWeight dw(hw);
  h3::linear::Weight w_run = dw.view;
  if (break_lora) w_run.lora_up = nullptr;
  const DeviceBuf<__nv_bfloat16> x_dev(x_host);
  DeviceBuf<std::uint8_t> coded_mem(int4_coded_bytes(path, m, hw.k, hw.rank, hw.grp));
  DeviceBuf<__nv_bfloat16> y_dev(sz(m, hw.n));
  const h3::linear::Coded coded = h3::linear::quantize(h3::linear::Format::int4, path, h3::linear::Input::plain,
                                                       x_dev.ptr, m, hw.k, coded_mem.ptr, 0, &w_run);
  h3::linear::multiply(h3::linear::Format::int4, path, coded, w_run, y_dev.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto y_host = y_dev.download();
  double worst = 0.0;
  for (int r : sample_rows) {
    const auto ref = oracle_row_int4(x_host.data() + sz(r, hw.k), hw, path, break_nibble);
    worst = std::max(worst, rel_l2(y_host.data() + sz(r, hw.n), ref.data(), ref.size()));
  }
  return worst;
}

inline double check_int4_dual_swiglu(Rng& rng, h3::linear::Path path, int m, int n_half, int k, int rank, int grp) {
  const Int4DeviceWeight dw(make_int4_weight(rng, n_half * 2, k, rank, grp));
  const DeviceBuf<__nv_bfloat16> x_dev(rand_bf16_g4(rng, sz(m, k)));
  DeviceBuf<std::uint8_t> coded_mem(int4_coded_bytes(path, m, k, rank, grp));
  const h3::linear::Coded coded = h3::linear::quantize(h3::linear::Format::int4, path, h3::linear::Input::plain,
                                                       x_dev.ptr, m, k, coded_mem.ptr, 0, &dw.view);
  DeviceBuf<__nv_bfloat16> y_full(sz(m, n_half * 2)), y_swi(sz(m, n_half));
  h3::linear::multiply(h3::linear::Format::int4, path, coded, dw.view, y_full.ptr, 0);
  h3::linear::multiply_swiglu(h3::linear::Format::int4, path, coded, dw.view, y_swi.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return rel_l2(y_swi.download(), swiglu_host(y_full.download().data(), m, n_half));
}

inline std::size_t check_int4_gate(Rng& rng, h3::linear::Path path, int m, int n, int k, int rank, int grp, int begin) {
  const Int4DeviceWeight dw(make_int4_weight(rng, n, k, rank, grp));
  const int total = begin + m;
  const DeviceBuf<__nv_bfloat16> x_dev(rand_bf16_g4(rng, sz(m, k)));
  const auto h_init = rand_bf16_g4(rng, sz(total, n));
  DeviceBuf<__nv_bfloat16> h_ref(h_init), h_fus(h_init), y_tmp(sz(m, n));
  const DeviceBuf<float> g_dev(rand_f32_g4(rng, sz(2, n), 0.5));
  const DeviceBuf<h3::norm::Range> r_dev(std::vector<h3::norm::Range>{{0, begin + m / 2, 0}, {begin + m / 2, total, 1}});
  const DeviceBuf<h3::norm::Range> r_ref_dev(std::vector<h3::norm::Range>{{0, m / 2, 0}, {m / 2, m, 1}});
  DeviceBuf<std::uint8_t> coded_mem(int4_coded_bytes(path, m, k, rank, grp));
  const h3::linear::Coded coded = h3::linear::quantize(h3::linear::Format::int4, path, h3::linear::Input::plain,
                                                       x_dev.ptr, m, k, coded_mem.ptr, 0, &dw.view);
  h3::linear::multiply(h3::linear::Format::int4, path, coded, dw.view, y_tmp.ptr, 0);
  h3::norm::gate(h_ref.ptr + sz(begin, n), y_tmp.ptr, g_dev.ptr, n, r_ref_dev.ptr, 2, n, 0);
  h3::linear::multiply_gate(h3::linear::Format::int4, path, coded, dw.view, {h_fus.ptr, g_dev.ptr, n, r_dev.ptr, 2, begin}, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto a = h_ref.download(), b = h_fus.download();
  return count_diff_bytes(a.data(), b.data(), a.size() * sizeof(__nv_bfloat16));
}

struct Int4NormParity {
  int q_diffs = 0;
  int q_big_diffs = 0;
  std::size_t q_bytes = 0;
  double t_rel = 0.0;
  double y_rel = 0.0;
};

inline Int4NormParity check_int4_quantize_norm(Rng& rng, h3::linear::Path path, int begin, int m, int n, int cols,
                                               int rank, int grp) {
  const Int4DeviceWeight dw(make_int4_weight(rng, n, cols, rank, grp));
  const int total = begin + m;
  const auto x_init = rand_bf16_g4(rng, sz(total, cols));
  const auto y_res = rand_bf16_g4(rng, sz(total, cols), 0.5);
  std::vector<__nv_bfloat16> nw(sz(cols));
  for (auto& v : nw) v = __float2bfloat16_rn(static_cast<float>(0.8 + 0.4 * rng.uniform()));
  const auto ranges = begin == 0 ? std::vector<h3::norm::Range>{{0, total, 0}}
                                 : std::vector<h3::norm::Range>{{0, begin + m / 2, 0}, {begin + m / 2, total, 1}};
  const int n_tbl = static_cast<int>(ranges.size());
  DeviceBuf<__nv_bfloat16> x1(x_init), x2(x_init), y_d(y_res), nw_d(nw), mod_out(x_init.size()), sm_out(sz(m, cols));
  const DeviceBuf<float> sh_d(rand_f32_g4(rng, sz(n_tbl, cols), 0.1)), sc_d(rand_f32_g4(rng, sz(n_tbl, cols), 0.1));
  const DeviceBuf<float> gt_d(rand_f32_g4(rng, sz(n_tbl, cols), 0.3));
  const DeviceBuf<h3::norm::Range> r_d(ranges);

  h3::norm::gate(x1.ptr, y_d.ptr, gt_d.ptr, cols, r_d.ptr, n_tbl, cols, 0);
  h3::norm::modulate(x1.ptr, nw_d.ptr, 1e-6f, sh_d.ptr, sc_d.ptr, cols, r_d.ptr, n_tbl, cols, mod_out.ptr, 0);
  const std::size_t cb = int4_coded_bytes(path, m, cols, rank, grp);
  DeviceBuf<std::uint8_t> mem1(cb), mem2(cb);
  const h3::linear::Coded c1 = h3::linear::quantize(h3::linear::Format::int4, path, h3::linear::Input::plain,
                                                    mod_out.ptr + sz(begin, cols), m, cols, mem1.ptr, 0, &dw.view);
  const h3::linear::Norm ncfg{nw_d.ptr, 1e-6f, sh_d.ptr, sc_d.ptr, cols, r_d.ptr, n_tbl, h3::linear::Residual{y_d.ptr, gt_d.ptr}};
  const h3::linear::Coded c2 = h3::linear::quantize_norm(h3::linear::Format::int4, path, ncfg, x2.ptr, begin, m, cols,
                                                         mem2.ptr, 0, &dw.view, sm_out.ptr);
  DeviceBuf<__nv_bfloat16> y1(sz(m, n)), y2(sz(m, n));
  h3::linear::multiply(h3::linear::Format::int4, path, c1, dw.view, y1.ptr, 0);
  h3::linear::multiply(h3::linear::Format::int4, path, c2, dw.view, y2.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  Int4NormParity out;
  out.y_rel = rel_l2(y2.download(), y1.download());
  if (path == h3::linear::Path::base) {
    out.q_bytes = sz(m, cols / 2);
    const auto q1 = download_vec<std::uint8_t>(c1.codes, out.q_bytes), q2 = download_vec<std::uint8_t>(c2.codes, out.q_bytes);
    for (std::size_t i = 0; i < out.q_bytes; ++i) {
      if (q1[i] != q2[i]) {
        ++out.q_diffs;
        if (std::abs(unpack_s4(q1[i], 0) - unpack_s4(q2[i], 0)) > 1 || std::abs(unpack_s4(q1[i], 1) - unpack_s4(q2[i], 1)) > 1)
          ++out.q_big_diffs;
      }
    }
    const std::size_t t_elems = sz(m, rank);
    out.t_rel = rel_l2(download_vec<__nv_bfloat16>(c2.lora_t, t_elems), download_vec<__nv_bfloat16>(c1.lora_t, t_elems));
  }
  return out;
}

struct SwiGluQuantParity {
  std::size_t q_diffs = 0;
  std::size_t s_diffs = 0;
  double t_rel = 0.0;
  double y_rel = 0.0;
};

inline SwiGluQuantParity check_int4_swiglu_quantize(Rng& rng, h3::linear::Path path, int m, int k_fc1, int n_half,
                                                    int n_fc2, int r_fc1, int r_fc2, int grp, bool break_codes = false,
                                                    double x_amp = 0.4) {
  const Int4DeviceWeight d_fc1(make_int4_weight(rng, 2 * n_half, k_fc1, r_fc1, grp));
  const Int4DeviceWeight d_fc2(make_int4_weight(rng, n_fc2, n_half, r_fc2, grp));
  const DeviceBuf<__nv_bfloat16> x_dev(rand_bf16_g4(rng, sz(m, k_fc1), x_amp));
  DeviceBuf<std::uint8_t> c1_mem(int4_coded_bytes(path, m, k_fc1, r_fc1, grp));
  const h3::linear::Coded c1 = h3::linear::quantize(h3::linear::Format::int4, path, h3::linear::Input::plain, x_dev.ptr,
                                                    m, k_fc1, c1_mem.ptr, 0, &d_fc1.view);

  DeviceBuf<__nv_bfloat16> mid(sz(m, n_half)), y_ref(sz(m, n_fc2)), y_fus(sz(m, n_fc2));
  DeviceBuf<std::uint8_t> c_ref_mem(int4_coded_bytes(path, m, n_half, r_fc2, grp));
  DeviceBuf<std::uint8_t> c_fus_mem(int4_coded_bytes(path, m, n_half, r_fc2, grp));
  DeviceBuf<float> scratch_f32(sz(m, n_half / grp) * sz(r_fc2));
  h3::linear::multiply_swiglu(h3::linear::Format::int4, path, c1, d_fc1.view, mid.ptr, 0);
  const h3::linear::Coded c_ref = h3::linear::quantize(h3::linear::Format::int4, path, h3::linear::Input::plain,
                                                       mid.ptr, m, n_half, c_ref_mem.ptr, 0, &d_fc2.view);
  h3::linear::multiply(h3::linear::Format::int4, path, c_ref, d_fc2.view, y_ref.ptr, 0);

  const h3::linear::Coded c_fus =
      path == h3::linear::Path::w4a8
          ? h3::linear::w4a8::multiply_swiglu_quantize(c1, d_fc1.view, d_fc2.view, c_fus_mem.ptr, scratch_f32.ptr, 0)
          : h3::linear::int4::multiply_swiglu_quantize(c1, d_fc1.view, d_fc2.view, c_fus_mem.ptr, scratch_f32.ptr, 0);
  if (break_codes) CUDA_CHECK(cudaMemset(const_cast<void*>(c_fus.codes), 0, 64));
  h3::linear::multiply(h3::linear::Format::int4, path, c_fus, d_fc2.view, y_fus.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::size_t q_bytes = sz(m, path == h3::linear::Path::w4a8 ? n_half : (n_half / 2));
  const std::size_t s_elems = sz(n_half / grp, c_ref.scale_stride), t_elems = sz(m, r_fc2);
  return {count_diffs(download_vec<std::uint8_t>(c_ref.codes, q_bytes), download_vec<std::uint8_t>(c_fus.codes, q_bytes)),
          count_diffs(download_vec<std::uint16_t>(c_ref.group_scale, s_elems), download_vec<std::uint16_t>(c_fus.group_scale, s_elems)),
          rel_l2(download_vec<__nv_bfloat16>(c_fus.lora_t, t_elems), download_vec<__nv_bfloat16>(c_ref.lora_t, t_elems), true),
          rel_l2(y_fus.download(), y_ref.download(), true)};
}

}
