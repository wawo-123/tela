#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_prefill.h"
#include "kernels/attn/phases.h"
#include "kernels/flash/flash.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::download_vec;
using test_gpu::rand_bf16;

void check_all_finite(const std::vector<__nv_bfloat16>& v, const std::string& label) {
  for (std::size_t i = 0; i < v.size(); ++i) {
    require(std::isfinite(__bfloat162float(v[i])), label + ": non-finite output at index " + std::to_string(i));
  }
}

std::vector<int> sample_indices(int n, std::initializer_list<int> extra) {
  std::vector<int> idx;
  if (n <= 48) {
    idx.resize(std::size_t(n));
    for (int i = 0; i < n; ++i) idx[std::size_t(i)] = i;
    return idx;
  }
  for (int v : extra) {
    if (v >= 0 && v < n) idx.push_back(v);
  }
  const int step = std::max(1, n / 12);
  for (int i = 0; i < n; i += step) idx.push_back(i);
  std::sort(idx.begin(), idx.end());
  idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
  return idx;
}

struct AttnOracle {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  const __nv_bfloat16* got = nullptr;
  long long q_row_stride = 0;
  long long q_head_stride = 0;
  long long kv_row_stride = 0;
  long long kv_head_stride = 0;
  int kv_rows = 0;
  int pos0 = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  float attn_scale = 0.0f;
  bool causal = false;
  int window_size = 0;
  float softcap = 0.0f;
  double abs_tol = 2e-3;
  const char* label = "attn";
};

double check_attn_oracle(const AttnOracle& o, const std::vector<int>& check_rows) {
  const int gqa = o.q_heads / o.kv_heads;
  const double scale = o.attn_scale > 0.f ? double(o.attn_scale) : (1.0 / std::sqrt(double(o.head_dim)));
  const bool swa = o.window_size > 0;
  const bool use_cap = o.softcap > 0.f;
  double max_abs = 0.0;
  std::vector<double> scores(static_cast<std::size_t>(o.kv_rows));

  for (int qr : check_rows) {
    const int qpos = o.pos0 + qr;
    for (int h = 0; h < o.q_heads; ++h) {
      const int g = h / gqa;
      const __nv_bfloat16* qp = o.q + std::size_t(qr) * o.q_row_stride + std::size_t(h) * o.q_head_stride;
      double mx = -std::numeric_limits<double>::infinity();
      for (int kr = 0; kr < o.kv_rows; ++kr) {
        const bool ok = (!o.causal || kr <= qpos) &&
                        (!swa || (kr > qpos - o.window_size && (o.causal || kr < qpos + o.window_size)));
        if (!ok) {
          scores[std::size_t(kr)] = -std::numeric_limits<double>::infinity();
          continue;
        }
        const __nv_bfloat16* kp = o.k + std::size_t(kr) * o.kv_row_stride + std::size_t(g) * o.kv_head_stride;
        double dot = 0.0;
        for (int c = 0; c < o.head_dim; ++c) dot += double(__bfloat162float(qp[c])) * double(__bfloat162float(kp[c]));
        double sc = dot * scale;
        if (use_cap) sc = double(o.softcap) * std::tanh(sc / double(o.softcap));
        scores[std::size_t(kr)] = sc;
        mx = std::max(mx, sc);
      }
      double den = 0.0;
      for (int kr = 0; kr < o.kv_rows; ++kr) {
        const double w = std::isfinite(scores[std::size_t(kr)]) ? std::exp(scores[std::size_t(kr)] - mx) : 0.0;
        scores[std::size_t(kr)] = w;
        den += w;
      }
      const __nv_bfloat16* gp = o.got + (std::size_t(qr) * o.q_heads + h) * o.head_dim;
      for (int c = 0; c < o.head_dim; ++c) {
        double acc = 0.0;
        for (int kr = 0; kr < o.kv_rows; ++kr) {
          const double w = scores[std::size_t(kr)];
          if (w == 0.0) continue;
          const __nv_bfloat16* vp = o.v + std::size_t(kr) * o.kv_row_stride + std::size_t(g) * o.kv_head_stride;
          acc += w * double(__bfloat162float(vp[c]));
        }
        const double ref = den > 0.0 ? (acc / den) : 0.0;
        const double err = std::abs(double(__bfloat162float(gp[c])) - ref);
        const double tol = std::max(o.abs_tol, 1.5e-2 * std::abs(ref));
        require(err <= tol, std::string(o.label) + " oracle mismatch: err=" + std::to_string(err) +
                                " ref=" + std::to_string(ref) + " tol=" + std::to_string(tol));
        max_abs = std::max(max_abs, err);
      }
    }
  }
  return max_abs;
}

void run_gqa_case(const char* name, int tokens, int kv_len, int pos0, int q_heads, int kv_heads,
                  bool causal, int window_size, float softcap, bool inject_swa_outliers, std::uint64_t seed) {
  constexpr int k_d = 256;
  Rng rng(seed);
  auto q = rand_bf16(rng, std::size_t(tokens) * q_heads * k_d, 0.5);
  auto k = rand_bf16(rng, std::size_t(kv_len) * kv_heads * k_d, 0.5);
  auto v = rand_bf16(rng, std::size_t(kv_len) * kv_heads * k_d, 0.4);

  if (inject_swa_outliers && window_size > 0 && kv_len > window_size) {
    const int gqa = q_heads / kv_heads;
    struct OutlierPair {
      int qt, kt, half;
      float v_val;
    };
    const OutlierPair pairs[] = {
        {0, window_size, 0, 40.0f},
        {window_size, 0, 1, -40.0f},
        {kv_len - 1 - window_size, kv_len - 1, 0, 40.0f},
        {tokens - 1, tokens - 1 - window_size, 1, -40.0f},
    };
    for (const auto& pr : pairs) {
      if (pr.qt < 0 || pr.qt >= tokens || pr.kt < 0 || pr.kt >= kv_len) continue;
      const int c0 = pr.half * (k_d / 2), c1 = c0 + (k_d / 2);
      for (int g = 0; g < kv_heads; ++g) {
        for (int c = 0; c < k_d; ++c) {
          const float val = (c >= c0 && c < c1) ? ((c & 1) ? 6.0f : -6.0f) : 0.0f;
          k[(std::size_t(pr.kt) * kv_heads + g) * k_d + c] = __float2bfloat16_rn(val);
          v[(std::size_t(pr.kt) * kv_heads + g) * k_d + c] = __float2bfloat16_rn(pr.v_val);
          for (int q_sub = 0; q_sub < gqa; ++q_sub) {
            q[(std::size_t(pr.qt) * q_heads + g * gqa + q_sub) * k_d + c] = __float2bfloat16_rn(val);
          }
        }
      }
    }
  }

  DeviceBuf<__nv_bfloat16> dq(q), dk(k), dv(v), dout(q.size());
  kernels::GqaPrefill args{};
  args.q = dq.ptr;
  args.k = dk.ptr;
  args.v = dv.ptr;
  args.out = dout.ptr;
  args.tokens = tokens;
  args.kv_len = kv_len;
  args.pos0 = pos0;
  args.q_heads = q_heads;
  args.kv_heads = kv_heads;
  args.head_dim = k_d;
  args.attn_scale = 1.f / std::sqrt(float(k_d));
  args.causal = causal;
  args.window_size = window_size;
  args.softcap = softcap;

  kernels::gqa_prefill(args, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = download_vec<__nv_bfloat16>(dout.ptr, q.size());
  check_all_finite(got, name);

  const auto check_toks = sample_indices(
      tokens, {0, 1, 2, 31, 32, 63, 64, tokens - 4097, tokens - 4096, tokens - 4095, 4095, 4096, tokens - 2,
               tokens - 1});
  const double max_abs = check_attn_oracle(
      {q.data(), k.data(), v.data(), got.data(), 1LL * q_heads * k_d, k_d, 1LL * kv_heads * k_d, k_d, kv_len, pos0,
       q_heads, kv_heads, k_d, args.attn_scale, causal, window_size, softcap, 2e-3, "gqa_prefill"},
      check_toks);
  std::printf("  gqa_prefill %-24s L=%d/%d max_abs=%.5f\n", name, tokens, kv_len, max_abs);
}

void test_gqa_prefill() {
  for (int l : {1, 37, 4096, 4097, 4200}) {
    const std::string tag = "swa4096_cap50_L" + std::to_string(l);
    run_gqa_case(tag.c_str(), l, l, 0, 16, 8, false, 4096, 50.0f, l >= 4096, 0x1001ull + std::uint64_t(l));
  }
  run_gqa_case("full_cap50_L131", 131, 131, 0, 16, 8, false, 0, 50.0f, false, 0x2001ull);
  run_gqa_case("causal_swa64_cap30", 85, 102, 17, 16, 8, true, 64, 30.0f, false, 0x2002ull);
  run_gqa_case("causal_full_nocap", 97, 97, 0, 16, 8, true, 0, 0.0f, false, 0x2003ull);

  DeviceBuf<__nv_bfloat16> dq(256 * 16), dk(256 * 8), dv(256 * 8), dout(256 * 16);
  auto base_args = [&]() {
    kernels::GqaPrefill a{};
    a.q = dq.ptr;
    a.k = dk.ptr;
    a.v = dv.ptr;
    a.out = dout.ptr;
    a.tokens = 1;
    a.kv_len = 1;
    a.q_heads = 16;
    a.kv_heads = 8;
    a.head_dim = 256;
    return a;
  };
  {
    auto a = base_args();
    a.tokens = 0;
    require(!error_of([&] { kernels::gqa_prefill(a, nullptr); }).empty(), "gqa_prefill must reject tokens == 0");
  }
  {
    auto a = base_args();
    a.kv_len = 0;
    require(!error_of([&] { kernels::gqa_prefill(a, nullptr); }).empty(), "gqa_prefill must reject kv_len == 0");
  }
  {
    auto a = base_args();
    a.window_size = -1;
    require(!error_of([&] { kernels::gqa_prefill(a, nullptr); }).empty(), "gqa_prefill must reject window_size < 0");
  }
  {
    auto a = base_args();
    a.softcap = -5.0f;
    require(!error_of([&] { kernels::gqa_prefill(a, nullptr); }).empty(), "gqa_prefill must reject softcap < 0");
  }
  {
    auto a = base_args();
    a.softcap = std::numeric_limits<float>::quiet_NaN();
    require(!error_of([&] { kernels::gqa_prefill(a, nullptr); }).empty(), "gqa_prefill must reject NaN softcap");
  }
  {
    auto a = base_args();
    a.out = dq.ptr;
    require(!error_of([&] { kernels::gqa_prefill(a, nullptr); }).empty(), "gqa_prefill must reject out == q overlap");
  }
}

void run_flash_case(const char* name, int q_rows, int kv_rows, int q_heads, int kv_heads, int d,
                    flash::Mask mask, std::uint64_t seed) {
  Rng rng(seed);
  const long long q_row_stride = 1LL * q_heads * d;
  const long long kv_width = 1LL * kv_heads * d;
  const long long kv_row_stride = 3LL * kv_width;
  auto q = rand_bf16(rng, std::size_t(q_rows) * q_row_stride, 0.5);
  auto kv = rand_bf16(rng, std::size_t(kv_rows) * kv_row_stride, 0.5);

  DeviceBuf<__nv_bfloat16> dq(q), dkv(kv), dout(std::size_t(q_rows) * q_heads * d);
  flash::Args a{};
  a.q = dq.ptr;
  a.k = dkv.ptr + kv_width;
  a.v = dkv.ptr + 2 * kv_width;
  a.row_stride = q_row_stride;
  a.head_stride = d;
  a.kv_rows = kv_rows;
  a.kv_row_stride = kv_row_stride;
  a.kv_head_stride = d;
  a.rows = q_rows;
  a.q_heads = q_heads;
  a.kv_heads = kv_heads;
  a.head_dim = d;
  a.mask = mask;
  a.out = dout.ptr;

  flash::attend(a, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = download_vec<__nv_bfloat16>(dout.ptr, dout.count);
  check_all_finite(got, name);

  const auto check_rows = sample_indices(q_rows, {0, 1, 63, 64, q_rows - 2, q_rows - 1});
  const double max_abs = check_attn_oracle(
      {q.data(), kv.data() + kv_width, kv.data() + 2 * kv_width, got.data(), q_row_stride, d, kv_row_stride, d,
       kv_rows, 0, q_heads, kv_heads, d, 0.0f, mask == flash::Mask::causal, 0, 0.0f, 2e-3, "flash_nonsquare"},
      check_rows);
  std::printf("  flash %-26s D=%d Q=%d KV=%d max_abs=%.5f\n", name, d, q_rows, kv_rows, max_abs);
}

void test_flash_nonsquare() {
  run_flash_case("d128_full_576x4032", 576, 4032, 8, 8, 128, flash::Mask::full, 0x3001ull);
  run_flash_case("d128_full_576x650_gqa", 576, 650, 8, 4, 128, flash::Mask::full, 0x3002ull);
  run_flash_case("d128_causal_576x650", 576, 650, 8, 4, 128, flash::Mask::causal, 0x3003ull);
  run_flash_case("d64_full_193x311", 193, 311, 12, 12, 64, flash::Mask::full, 0x3004ull);
  run_flash_case("d72_causal_137x89", 137, 89, 4, 4, 72, flash::Mask::causal, 0x3005ull);
  run_flash_case("d72_full_137x89", 137, 89, 4, 4, 72, flash::Mask::full, 0x3006ull);

  {
    const int q_rows = 65, kv_rows = 131, h = 4, d = 128;
    Rng rng(0x3007ull);
    auto q = rand_bf16(rng, std::size_t(q_rows) * h * d, 0.5);
    auto k = rand_bf16(rng, std::size_t(kv_rows) * h * d, 0.5);
    auto v = rand_bf16(rng, std::size_t(kv_rows) * h * d, 0.5);
    DeviceBuf<__nv_bfloat16> dq(q), dk(k), dv(v), dout(q.size());
    flash::Args a{};
    a.q = dq.ptr;
    a.k = dk.ptr;
    a.v = dv.ptr;
    a.row_stride = h * d;
    a.head_stride = d;
    a.kv_rows = kv_rows;
    a.kv_row_stride = h * d;
    a.kv_head_stride = d;
    a.rows = q_rows;
    a.q_heads = h;
    a.kv_heads = h;
    a.head_dim = d;
    a.norm = flash::Norm::rms;
    a.eps = 1e-6f;
    a.mask = flash::Mask::full;
    a.out = dout.ptr;
    flash::attend(a, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = download_vec<__nv_bfloat16>(dout.ptr, dout.count);
    check_all_finite(got, "flash_rms_nonsquare");

    auto rms_norm_heads = [&](const std::vector<__nv_bfloat16>& src, int rows) {
      std::vector<__nv_bfloat16> out(src.size());
      for (int r = 0; r < rows; ++r) {
        for (int hi = 0; hi < h; ++hi) {
          const std::size_t base = (std::size_t(r) * h + hi) * d;
          double ss = 0.0;
          for (int c = 0; c < d; ++c) {
            const double val = double(__bfloat162float(src[base + c]));
            ss += val * val;
          }
          const double inv = 1.0 / std::sqrt(ss / double(d) + 1e-6);
          for (int c = 0; c < d; ++c) {
            out[base + c] = __float2bfloat16_rn(float(double(__bfloat162float(src[base + c])) * inv));
          }
        }
      }
      return out;
    };
    const auto q_rms = rms_norm_heads(q, q_rows);
    const auto k_rms = rms_norm_heads(k, kv_rows);
    const auto check_rows = sample_indices(q_rows, {0, 1, 31, 32, q_rows - 2, q_rows - 1});
    const double max_abs = check_attn_oracle(
        {q_rms.data(), k_rms.data(), v.data(), got.data(), 1LL * h * d, d, 1LL * h * d, d, kv_rows, 0, h, h, d, 0.0f,
         false, 0, 0.0f, 3e-3, "flash_rms_nonsquare"},
        check_rows);
    std::printf("  flash %-26s D=%d Q=%d KV=%d max_abs=%.5f\n", "d128_rms_full_65x131", d, q_rows, kv_rows, max_abs);
  }

  {
    DeviceBuf<__nv_bfloat16> dq(64 * 4 * 128), dk(128 * 4 * 128), dv(128 * 4 * 128), dout(64 * 4 * 128);
    DeviceBuf<std::int32_t> dsegs(std::vector<std::int32_t>{0, 32, 64});
    DeviceBuf<float2> drope(64 * 64);
    flash::Args a{};
    a.q = dq.ptr;
    a.k = dk.ptr;
    a.v = dv.ptr;
    a.row_stride = 4 * 128;
    a.head_stride = 128;
    a.rows = 64;
    a.kv_rows = 128;
    a.q_heads = 4;
    a.kv_heads = 4;
    a.head_dim = 128;
    a.mask = flash::Mask::full;
    a.segments = dsegs.ptr;
    a.segment_count = 2;
    a.out = dout.ptr;
    require(!error_of([&] { flash::attend(a, nullptr); }).empty(),
            "flash::attend must reject segments with kv_rows != rows");
    a.segment_count = 1;
    require(!error_of([&] { flash::attend(a, nullptr); }).empty(),
            "flash::attend must reject segment_count == 1 with kv_rows != rows");
    a.segments = nullptr;
    a.rope = drope.ptr;
    a.rope_pairs = 64;
    require(!error_of([&] { flash::attend(a, nullptr); }).empty(),
            "flash::attend must reject fused RoPE with kv_rows != rows");
    a.rope = nullptr;
    a.rope_pairs = 0;
    a.kv_rows = -1;
    require(!error_of([&] { flash::attend(a, nullptr); }).empty(), "flash::attend must reject kv_rows < 0");
  }
}

void run_sage_case(const gpu::Facts& facts, int q_rows, int kv_rows, int heads, std::uint64_t seed) {
  constexpr int k_d = attn::head_dim;
  const long long width = 1LL * heads * k_d;
  const long long q_stride = width;
  const long long kv_stride = 3LL * width;

  Rng rng(seed);
  auto q = rand_bf16(rng, std::size_t(q_rows) * q_stride, 0.5);
  auto kv = rand_bf16(rng, std::size_t(kv_rows) * kv_stride, 0.5);

  DeviceBuf<__nv_bfloat16> dq(q), dkv(kv), dout(std::size_t(q_rows) * width);
  const auto check_rows = sample_indices(q_rows, {0, 1, 63, 64, q_rows - 2, q_rows - 1});

  const attn::Path paths[] = {attn::Path::mma_int8_f16, attn::Path::mma_int8, attn::Path::mma_fp8,
                              attn::Path::mma_fp4};
  const char* names[] = {"mma_int8_f16", "mma_int8", "mma_fp8", "mma_fp4(fp4_pv)"};

  const auto verify_sage = [&](const char* label, double tol = 5e-3) {
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = download_vec<__nv_bfloat16>(dout.ptr, dout.count);
    check_all_finite(got, label);
    const double max_abs = check_attn_oracle(
        {q.data(), kv.data() + width, kv.data() + 2 * width, got.data(), q_stride, k_d, kv_stride, k_d, kv_rows, 0,
         heads, heads, k_d, 0.0f, false, 0, 0.0f, tol, label},
        check_rows);
    std::printf("  sage %-18s Q=%d KV=%d H=%d max_abs=%.5f\n", label, q_rows, kv_rows, heads, max_abs);
    require(max_abs < tol, std::string(label) + ": max_abs " + std::to_string(max_abs) + " >= " + std::to_string(tol));
  };

  for (int pi = 0; pi < 4; ++pi) {
    const attn::Path path = paths[pi];
    if (!gpu::supported(path, facts)) continue;
    const std::size_t ws_bytes = attn::workspace_bytes(path, q_rows, heads, kv_rows);
    DeviceBuf<char> dws(ws_bytes);
    dout.fill_byte(0);

    attn::Args args{};
    args.q = dq.ptr;
    args.k = dkv.ptr + width;
    args.v = dkv.ptr + 2 * width;
    args.q_row_stride = q_stride;
    args.kv_row_stride = kv_stride;
    args.rows = q_rows;
    args.kv_rows = kv_rows;
    args.heads = heads;
    args.device = gpu::device(facts);
    args.path = path;
    args.workspace = dws.ptr;
    args.workspace_bytes = ws_bytes;
    args.out = dout.ptr;

    attn::Plan plan{};
    plan.keys = attn::Keys::all;
    plan.order = nullptr;
    plan.rows = {.active_rows = q_rows, .reuse = attn::Reuse::none};

    attn::attend(args, plan, nullptr);
    verify_sage(names[pi], path == attn::Path::mma_fp4 ? 8e-3 : 5e-3);
  }

  if (gpu::supported(attn::Path::mma_fp4, facts)) {
    const std::size_t ws_bytes = attn::dense_bytes(attn::Path::mma_fp4, kv_rows, heads);
    DeviceBuf<char> dws(ws_bytes);
    dout.fill_byte(0);
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, kv_rows, heads);
    const attn::Source src{.q = dq.ptr,
                           .k = dkv.ptr + width,
                           .v = dkv.ptr + 2 * width,
                           .row_stride = q_stride,
                           .head_stride = k_d,
                           .input = attn::Input::normed,
                           .queries = q_rows,
                           .kv_row_stride = kv_stride};
    const attn::Shape shape = attn::pick_fp4_shape_120a(gpu::device(facts), attn::Fp4PvMode::fp8);
    attn::prepare_dense_fp4_120a(src, nullptr, kv_rows, heads, ops, attn::Fp4PvMode::fp8, nullptr);
    attn::run_dense_fp4_120a(src, nullptr, q_rows, heads, ops, shape, attn::Fp4PvMode::fp8, dout.ptr, nullptr, 0,
                             kv_rows);
    verify_sage("mma_fp4(fp8_pv)");
  }
}

void test_sage_negative_guards(const gpu::Facts& facts) {
  constexpr int k_q = 64, k_kv = 130, k_h = 4, k_d = attn::head_dim;
  const long long width = 1LL * k_h * k_d;
  const long long kv_stride = 3LL * width;
  const std::size_t ws_bytes = attn::workspace_bytes(attn::Path::mma_int8, k_q, k_h, k_kv);

  DeviceBuf<__nv_bfloat16> dq(std::size_t(k_q) * width);
  DeviceBuf<__nv_bfloat16> dkv(std::size_t(k_kv) * kv_stride);
  DeviceBuf<__nv_bfloat16> dout(std::size_t(k_q) * width);
  DeviceBuf<char> dws(ws_bytes);
  DeviceBuf<std::int32_t> dord(std::size_t(k_h) * k_q);

  auto make_args = [&]() {
    attn::Args a{};
    a.q = dq.ptr;
    a.k = dkv.ptr + width;
    a.v = dkv.ptr + 2 * width;
    a.q_row_stride = width;
    a.kv_row_stride = kv_stride;
    a.rows = k_q;
    a.kv_rows = k_kv;
    a.heads = k_h;
    a.device = gpu::device(facts);
    a.path = attn::Path::mma_int8;
    a.workspace = dws.ptr;
    a.workspace_bytes = ws_bytes;
    a.out = dout.ptr;
    return a;
  };
  auto make_plan = [&]() {
    attn::Plan p{};
    p.keys = attn::Keys::all;
    p.order = nullptr;
    p.rows = {.active_rows = k_q, .reuse = attn::Reuse::none};
    return p;
  };

  {
    auto a = make_args();
    auto p = make_plan();
    p.keys = attn::Keys::routed;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject Keys::routed with kv_rows != rows");
  }
  {
    auto a = make_args();
    auto p = make_plan();
    a.k = nullptr;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject q != nullptr && k == nullptr");
  }
  {
    auto a = make_args();
    auto p = make_plan();
    a.q = nullptr;
    a.qkv = dkv.ptr;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject partial separate pointer (q == nullptr && k != nullptr)");
  }
  {
    auto a = make_args();
    auto p = make_plan();
    a.q_row_stride = width - 1;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject q_row_stride < heads * 128");
  }
  {
    auto a = make_args();
    auto p = make_plan();
    a.kv_row_stride = width - 1;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject kv_row_stride < heads * 128");
  }
  {
    auto a = make_args();
    auto p = make_plan();
    a.out = dkv.ptr + (std::size_t(k_kv) + 2) * width;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject out overlapping strided tail of k/v");
  }
  {
    auto a = make_args();
    auto p = make_plan();
    p.order = dord.ptr;
    require(!error_of([&] { attn::attend(a, p, nullptr); }).empty(),
            "attend must reject non-square kv_rows with non-null order");
  }
}

}  // namespace

int main() {
  return test_gpu::run("vidu_attn", [] {
    const test_gpu::VramScope vram;
    const gpu::Facts facts = gpu::read(0);

    test_gqa_prefill();
    test_flash_nonsquare();
    run_sage_case(facts, 576, 4032, 8, 0x4001ull);
    run_sage_case(facts, 576, 650, 8, 0x4002ull);
    test_sage_negative_guards(facts);

    vram.check_clean("vidu_attn");
  });
}
