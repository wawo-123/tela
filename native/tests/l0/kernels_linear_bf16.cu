#include "check.h"
#include "core/check.h"
#include "kernels/linear/linear.h"
#include "linear_oracle.cuh"
#include "test_gpu_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

using check::require;
using h3::linear::Coded;
using h3::linear::Input;
using h3::linear::Weight;
using test_gpu::DeviceBuf;
using test_gpu::Fnv1a64;
using test_gpu::sz;

struct Shape {
  const char* name;
  int n, k;
  bool has_bias;
};

constexpr Shape k_shapes[] = {{"condition_proj", 5376, 5120, true}, {"qkv", 21504, 5376, false},
                              {"out", 5376, 7168, false},           {"fc1", 28672, 5376, false},
                              {"fc2", 5376, 14336, false}};
constexpr int k_crush_rows = 2462;
constexpr std::uint64_t k_bit_lock_86 = 0x83495f275071718bull;
constexpr std::uint64_t k_fnv_seed = 1469598103934665603ull;

__global__ void fill_kernel(__nv_bfloat16* out, std::size_t count, std::uint32_t seed, float scale) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761u ^ seed;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  h *= 3266489917u;
  h ^= h >> 16;
  out[i] = __float2bfloat16_rn((static_cast<float>(h) / 2147483648.f - 1.f) * scale);
}

void fill(__nv_bfloat16* out, std::size_t count, std::uint32_t seed, float scale) {
  fill_kernel<<<static_cast<unsigned>((count + 255u) / 256u), 256>>>(out, count, seed, scale);
  CUDA_CHECK(cudaGetLastError());
}

struct Case {
  DeviceBuf<__nv_bfloat16> x, w, bias, y;
  Weight weight{};
  int rows;
  Case(const Shape& s, int rows_, std::uint32_t seed)
      : x(sz(rows_, s.k)), w(sz(s.n, s.k)), bias(sz(s.n)), y(sz(rows_, s.n)), rows(rows_) {
    fill(x.ptr, x.count, seed, 1.7320508f);
    fill(w.ptr, w.count, seed + 1u, 1.7320508f / std::sqrt(static_cast<float>(s.k)));
    fill(bias.ptr, bias.count, seed + 2u, 1.7320508f);
    weight = {w.ptr, nullptr, s.has_bias ? bias.ptr : nullptr, s.n, s.k};
  }
  void multiply() const {
    const Coded coded = h3::linear::bf16::quantize(Input::plain, x.ptr, rows, weight.cols, nullptr, nullptr);
    h3::linear::bf16::multiply(coded, weight, y.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
};

void check_gemm(const Shape& s, int rows) {
  const Case c(s, rows, 7u);
  c.multiply();
  const oracle::Errors e = oracle::compare(c.x.ptr, c.w.ptr, c.weight.bias, c.y.ptr, nullptr, rows, s.n, s.k);
  std::printf("  %-14s rows=%-5d rel L2 vs FP64: ours %.4e, correctly rounded %.4e (+ spread %.1e)\n", s.name, rows,
              e.a.rel, e.b.rel, e.b.spread);
  require(e.a.rel <= e.b.rel + e.b.spread, std::string(s.name) + " rows=" + std::to_string(rows) + ": error above the floor of a BF16 result");
}

void check_swiglu() {
  const int rows = 37, cols = 14336;
  const std::size_t n = sz(rows, cols);
  DeviceBuf<__nv_bfloat16> x(2u * n), memory(n);
  fill(x.ptr, 2u * n, 11u, 6.f);
  require(h3::linear::bf16::coded_bytes(Input::plain, rows, cols) == 0, "a plain view needs no memory");
  require(h3::linear::bf16::coded_bytes(Input::swiglu, rows, cols) == n * 2u, "swiglu coded bytes");
  require(h3::linear::bf16::quantize(Input::plain, x.ptr, rows, cols, nullptr, nullptr).codes == x.ptr, "plain must be a view of x");

  const Coded coded = h3::linear::bf16::quantize(Input::swiglu, x.ptr, rows, cols, memory.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto in = x.download(), out = test_gpu::download_vec<__nv_bfloat16>(coded.codes, n);
  const auto want = test_gpu::swiglu_host(in.data(), rows, cols);
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    worst = std::max(worst, std::fabs(test_gpu::scalar_f64(out[i]) - want[i]) / std::max(std::fabs(want[i]), 1e-30));
  std::printf("  swiglu         worst relative error vs FP64 %.3e (half a BF16 step is %.3e)\n", worst, std::ldexp(1.0, -8));
  require(worst <= std::ldexp(1.0, -8) * 1.001, "swiglu is more than half a BF16 step from the oracle");
}

std::uint16_t round_bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void check_weight_conversion() {
  const int rows = 64, cols = 5120;
  const std::size_t n = sz(rows, cols);
  std::vector<float> values(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761u;
    h ^= h >> 15;
    std::uint32_t bits = (i % 4u == 0u) ? ((h & 0xffff0000u) | 0x8000u) : h;
    bits = (bits & 0x807fffffu) | 0x3f000000u;
    std::memcpy(&values[i], &bits, 4);
  }
  const DeviceBuf<float> w(values);
  DeviceBuf<float> back(n);
  DeviceBuf<__nv_bfloat16> codes(n);
  const Weight weight{codes.ptr, nullptr, nullptr, rows, cols};
  h3::linear::bf16::quantize_weight(w.ptr, weight, nullptr);
  const auto first = test_gpu::download_vec<std::uint16_t>(codes.ptr, n);
  for (std::size_t i = 0; i < n; ++i)
    require(first[i] == round_bits(values[i]), "weight " + std::to_string(i) + " is not rounded to nearest even");

  h3::linear::bf16::dequantize_weight(weight, back.ptr, nullptr);
  const auto widened = back.download();
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(first[i]) << 16;
    float want = 0.0f;
    std::memcpy(&want, &bits, 4);
    require(widened[i] == want, "dequantize at " + std::to_string(i));
  }
  std::printf("  weights        %zu values: nearest-even bits, widening exact\n", n);
}

void check_wide_dynamic_range() {
  constexpr Shape s{"wide_range", 256, 512, true};
  const int rows = 73;
  DeviceBuf<__nv_bfloat16> x(sz(rows, s.k)), w(sz(s.n, s.k)), bias(sz(s.n)), y(sz(rows, s.n));
  fill(x.ptr, x.count, 31u, 200000.f);
  fill(w.ptr, w.count, 32u, 1.f / 1024.f);
  fill(bias.ptr, bias.count, 33u, 100.f);
  const Weight weight{w.ptr, nullptr, bias.ptr, s.n, s.k};
  const Coded coded = h3::linear::bf16::quantize(Input::plain, x.ptr, rows, s.k, nullptr, nullptr);
  h3::linear::bf16::multiply(coded, weight, y.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out = y.download();
  for (std::size_t i = 0; i < out.size(); ++i) {
    const float v = __bfloat162float(out[i]);
    require(std::isfinite(v), "wide_range produced non-finite output at " + std::to_string(i));
  }
  const oracle::Errors e = oracle::compare(x.ptr, w.ptr, bias.ptr, y.ptr, nullptr, rows, s.n, s.k);
  std::printf("  wide_range     rows=%-5d rel L2 vs FP64: ours %.4e, correctly rounded %.4e (+ spread %.1e)\n", rows,
              e.a.rel, e.b.rel, e.b.spread);
  require(e.a.rel <= e.b.rel + e.b.spread, "wide_range error above the floor of a BF16 result");
}

void check_errors() {
  const Case c(k_shapes[0], 8, 3u);
  require(check::error_of([&] { h3::linear::bf16::multiply({c.x.ptr, nullptr, 8, k_shapes[0].k - 8}, c.weight, c.y.ptr, nullptr); }).find("columns") != std::string::npos,
          "a column mismatch must throw");
  require(check::error_of([&] { h3::linear::bf16::multiply({c.x.ptr, nullptr, 8, k_shapes[0].k}, c.weight, c.y.ptr + 1, nullptr); }).find("aligned") != std::string::npos,
          "a misaligned y must throw");
}

std::uint64_t hash_outputs(std::initializer_list<const Case*> cases) {
  std::uint64_t hash = k_fnv_seed;
  for (const Case* c : cases) {
    c->multiply();
    Fnv1a64 h(k_fnv_seed);
    h.add(c->y.download());
    hash = (hash ^ h.value) * 1099511628211ull;
  }
  return hash;
}

void check_bit_lock() {
  const Case condition(k_shapes[0], 300, 21u), fc2(k_shapes[4], 300, 22u), fc2_small(k_shapes[4], 37, 23u);
  const std::uint64_t hash = hash_outputs({&condition, &fc2, &fc2_small});
  require(hash == hash_outputs({&condition, &fc2, &fc2_small}), "the same inputs gave different bits on a second run");
  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
  std::printf("  bit lock       cc %d.%d hash %016llx\n", major, minor, static_cast<unsigned long long>(hash));
  if (major * 10 + minor == 86)
    require(hash == k_bit_lock_86, "the bits changed against the locked build (a change of numbers, not a bug fix, rewrites the lock)");
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_linear_bf16", [&] {
    bool fast = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    if (fast) {
      check_gemm({"fast_small", 256, 512, true}, 37);
      check_gemm({"fast_m1", 256, 512, false}, 1);
      check_wide_dynamic_range();
      check_swiglu();
      check_errors();
      return;
    }
    for (const Shape& shape : k_shapes)
      for (int rows : {k_crush_rows, 37, 1}) check_gemm(shape, rows);
    check_wide_dynamic_range();
    check_swiglu();
    check_weight_conversion();
    check_errors();
    check_bit_lock();
  });
}
