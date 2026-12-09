#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;

float rand_range(Rng& rng, float lo, float hi) { return lo + (hi - lo) * static_cast<float>(rng.uniform()); }

void fp64_attn_with_sinks(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                          const std::vector<__nv_bfloat16>& v, const std::vector<float>& sinks, int rows, int heads,
                          std::vector<double>& out) {
  constexpr int d = attn::head_dim;
  const double scale = 1.0 / std::sqrt(double(d));
  out.assign(std::size_t(rows) * heads * d, 0.0);
  std::vector<double> scores(static_cast<std::size_t>(rows));
  for (int h = 0; h < heads; ++h) {
    const double sink = double(sinks[static_cast<std::size_t>(h)]);
    for (int qi = 0; qi < rows; ++qi) {
      const __nv_bfloat16* qp = q.data() + (std::size_t(qi) * heads + h) * d;
      double m = sink;
      for (int ki = 0; ki < rows; ++ki) {
        const __nv_bfloat16* kp = k.data() + (std::size_t(ki) * heads + h) * d;
        double dot = 0.0;
        for (int c = 0; c < d; ++c) dot += double(__bfloat162float(qp[c])) * double(__bfloat162float(kp[c]));
        const double s = dot * scale;
        scores[static_cast<std::size_t>(ki)] = s;
        if (s > m) m = s;
      }
      double denom = std::exp(sink - m);
      double acc[d] = {};
      for (int ki = 0; ki < rows; ++ki) {
        const double w = std::exp(scores[static_cast<std::size_t>(ki)] - m);
        denom += w;
        const __nv_bfloat16* vp = v.data() + (std::size_t(ki) * heads + h) * d;
        for (int c = 0; c < d; ++c) acc[c] += w * double(__bfloat162float(vp[c]));
      }
      double* op = out.data() + (std::size_t(qi) * heads + h) * d;
      for (int c = 0; c < d; ++c) op[c] = acc[c] / denom;
    }
  }
}

struct ErrStats {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

ErrStats check_err(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref, int row_begin, int row_end,
                   int heads) {
  constexpr int d = attn::head_dim;
  double num = 0.0, den = 0.0, max_abs = 0.0;
  for (int r = row_begin; r < row_end; ++r) {
    for (int h = 0; h < heads; ++h) {
      for (int c = 0; c < d; ++c) {
        const std::size_t idx = (std::size_t(r) * heads + h) * d + c;
        const float g = __bfloat162float(got[idx]);
        require(std::isfinite(g), "non-finite output in attn sinks oracle");
        const double diff = std::fabs(double(g) - ref[idx]);
        if (diff > max_abs) max_abs = diff;
        num += diff * diff;
        den += ref[idx] * ref[idx];
      }
    }
  }
  return {den > 1e-12 ? std::sqrt(num / den) : std::sqrt(num), max_abs};
}

void test_dense_sinks(const gpu::Facts& facts, attn::Path path, const char* name, float tol) {
  constexpr int k_rows = 192, k_heads = 4, k_d = attn::head_dim;
  const std::size_t n_elems = std::size_t(k_rows) * k_heads * k_d;

  Rng rng(0x51A1C001ULL + static_cast<std::uint64_t>(path));
  std::vector<__nv_bfloat16> hq(n_elems), hk(n_elems), hv(n_elems);
  for (int h = 0; h < k_heads; ++h) {
    const float k_bias = (h & 1) ? 5.0f : -5.0f;
    const float v_bias = (h & 2) ? 5.0f : -5.0f;
    for (int r = 0; r < k_rows; ++r) {
      for (int c = 0; c < k_d; ++c) {
        const std::size_t idx = (std::size_t(r) * k_heads + h) * k_d + c;
        hq[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
        hk[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f) + k_bias);
        hv[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f) + v_bias);
      }
    }
  }

  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(n_elems);
  const std::size_t ws_bytes = attn::workspace_bytes(path, k_rows, k_heads, k_rows, k_heads, attn::Keys::all);
  DeviceBuf<std::byte> dws(ws_bytes);

  const std::vector<std::vector<float>> sink_cases = {
      {0.0f, 2.5f, -2.5f, 4.0f},
      {8.0f, 8.0f, 8.0f, 8.0f},
      {20.0f, 20.0f, 20.0f, 20.0f},
      {-20.0f, -20.0f, -20.0f, -20.0f},
  };
  const char* case_names[] = {"mixed", "dominant(+8)", "extreme(+20)", "suppressed(-20)"};
  const bool extreme_case[] = {false, false, true, false};

  for (std::size_t ci = 0; ci < sink_cases.size(); ++ci) {
    DeviceBuf<float> dsinks(sink_cases[ci]);
    attn::Args a{};
    a.q = dq.ptr;
    a.k = dk.ptr;
    a.v = dv.ptr;
    a.rows = k_rows;
    a.kv_rows = k_rows;
    a.heads = k_heads;
    a.kv_heads = k_heads;
    a.device = gpu::device(facts);
    a.path = path;
    a.workspace = dws.ptr;
    a.workspace_bytes = ws_bytes;
    a.out = dout.ptr;
    a.attn_sinks = dsinks.ptr;
    attn::Plan p{};
    p.keys = attn::Keys::all;
    p.rows = {.active_rows = k_rows, .reuse = attn::Reuse::none};
    attn::attend(a, p, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got = dout.download();
    std::vector<double> ref;
    fp64_attn_with_sinks(hq, hk, hv, sink_cases[ci], k_rows, k_heads, ref);
    const ErrStats st = check_err(got, ref, 0, k_rows, k_heads);
    std::printf("[sinks dense] %-13s %-16s rel_l2=%.5f max_abs=%.6f\n", name, case_names[ci], st.rel_l2, st.max_abs);
    if (extreme_case[ci]) require(st.max_abs < 0.03, "extreme(+20) attn_sinks max_abs exceeded tolerance");
    else require(st.rel_l2 < tol, "dense attn_sinks oracle exceeded tolerance");
  }

  std::vector<__nv_bfloat16> zq(n_elems, __float2bfloat16(0.0f));
  std::vector<__nv_bfloat16> zk(n_elems, __float2bfloat16(0.0f));
  std::vector<__nv_bfloat16> ov(n_elems, __float2bfloat16(1.0f));
  const std::vector<float> eq_sinks(k_heads, std::log(float(k_rows)));
  DeviceBuf<__nv_bfloat16> dzq(zq), dzk(zk), dov(ov);
  DeviceBuf<float> deq(eq_sinks);
  attn::Args a{};
  a.q = dzq.ptr;
  a.k = dzk.ptr;
  a.v = dov.ptr;
  a.rows = k_rows;
  a.kv_rows = k_rows;
  a.heads = k_heads;
  a.device = gpu::device(facts);
  a.path = path;
  a.workspace = dws.ptr;
  a.workspace_bytes = ws_bytes;
  a.out = dout.ptr;
  a.attn_sinks = deq.ptr;
  attn::Plan p{};
  p.keys = attn::Keys::all;
  p.rows = {.active_rows = k_rows, .reuse = attn::Reuse::none};
  attn::attend(a, p, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<__nv_bfloat16> half_out = dout.download();
  double max_half_err = 0.0;
  for (__nv_bfloat16 v : half_out) {
    const double e = std::fabs(double(__bfloat162float(v)) - 0.5);
    if (e > max_half_err) max_half_err = e;
  }
  std::printf("[sinks 1x-weight] %-13s max_abs_err_vs_0.5=%.5f\n", name, max_half_err);
  require(max_half_err < 0.04, "sink weight must be exact 1x (not 4x)");
}

void test_spark_splitk_sinks(const gpu::Facts& facts, attn::Path path, const char* name, float tol) {
  constexpr int k_video = 4096, k_dense = 128, k_rows = k_video + k_dense, k_heads = 2, k_d = attn::head_dim;
  const std::size_t n_elems = std::size_t(k_rows) * k_heads * k_d;

  Rng rng(0x5A012345ULL + static_cast<std::uint64_t>(path));
  std::vector<__nv_bfloat16> hq(n_elems), hk(n_elems), hv(n_elems);
  for (int h = 0; h < k_heads; ++h) {
    const float k_bias = (h & 1) ? 4.0f : -4.0f;
    const float v_bias = (h & 1) ? 1.5f : -1.5f;
    for (int r = 0; r < k_rows; ++r) {
      for (int c = 0; c < k_d; ++c) {
        const std::size_t idx = (std::size_t(r) * k_heads + h) * k_d + c;
        hq[idx] = __float2bfloat16(rand_range(rng, -0.5f, 0.5f));
        hk[idx] = __float2bfloat16(rand_range(rng, -0.5f, 0.5f) + k_bias);
        hv[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f) + v_bias);
      }
    }
  }

  std::vector<std::int32_t> perm(std::size_t(k_heads) * k_video);
  for (int h = 0; h < k_heads; ++h) {
    std::iota(perm.begin() + std::ptrdiff_t(h * k_video), perm.begin() + std::ptrdiff_t((h + 1) * k_video), 0);
  }
  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(n_elems);
  DeviceBuf<std::int32_t> dperm(perm);
  const std::size_t ws_bytes = attn::workspace_bytes(path, k_rows, k_heads, k_rows, k_heads, attn::Keys::routed);
  DeviceBuf<std::byte> dws(ws_bytes);

  const std::vector<std::vector<float>> sink_cases = {
      {std::log(float(k_rows)), 2.0f},
      {20.0f, 20.0f},
      {-20.0f, -20.0f},
  };
  const char* case_names[] = {"balanced", "extreme(+20)", "suppressed(-20)"};
  const bool extreme_case[] = {false, true, false};

  const double scale = 1.0 / std::sqrt(double(k_d));
  for (std::size_t ci = 0; ci < sink_cases.size(); ++ci) {
    DeviceBuf<float> dsinks(sink_cases[ci]);
    attn::Args a{};
    a.q = dq.ptr;
    a.k = dk.ptr;
    a.v = dv.ptr;
    a.rows = k_rows;
    a.kv_rows = k_rows;
    a.heads = k_heads;
    a.device = gpu::device(facts);
    a.path = path;
    a.workspace = dws.ptr;
    a.workspace_bytes = ws_bytes;
    a.out = dout.ptr;
    a.attn_sinks = dsinks.ptr;
    attn::Plan p{};
    p.keys = attn::Keys::routed;
    p.sparse_rows = k_video;
    p.topk = 0.25f;
    p.query_permutation = dperm.ptr;
    p.key_permutation = dperm.ptr;
    p.rows = {.active_rows = k_rows, .reuse = attn::Reuse::none};
    attn::attend(a, p, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<__nv_bfloat16> got = dout.download();
    for (std::size_t i = 0; i < got.size(); ++i)
      require(std::isfinite(__bfloat162float(got[i])), "non-finite output in spark split-K sinks");

    double num = 0.0, den = 0.0, max_abs = 0.0;
    std::vector<double> scores(static_cast<std::size_t>(k_rows));
    for (int h = 0; h < k_heads; ++h) {
      const double sink = double(sink_cases[ci][static_cast<std::size_t>(h)]);
      for (int qi = k_video; qi < k_rows; ++qi) {
        const __nv_bfloat16* qp = hq.data() + (std::size_t(qi) * k_heads + h) * k_d;
        double m = sink;
        for (int ki = 0; ki < k_rows; ++ki) {
          const __nv_bfloat16* kp = hk.data() + (std::size_t(ki) * k_heads + h) * k_d;
          double dot = 0.0;
          for (int c = 0; c < k_d; ++c) dot += double(__bfloat162float(qp[c])) * double(__bfloat162float(kp[c]));
          const double s = dot * scale;
          scores[static_cast<std::size_t>(ki)] = s;
          if (s > m) m = s;
        }
        double denom = std::exp(sink - m);
        double acc[k_d] = {};
        for (int ki = 0; ki < k_rows; ++ki) {
          const double w = std::exp(scores[static_cast<std::size_t>(ki)] - m);
          denom += w;
          const __nv_bfloat16* vp = hv.data() + (std::size_t(ki) * k_heads + h) * k_d;
          for (int c = 0; c < k_d; ++c) acc[c] += w * double(__bfloat162float(vp[c]));
        }
        for (int c = 0; c < k_d; ++c) {
          const double ref_v = acc[c] / denom;
          const double got_v = double(__bfloat162float(got[(std::size_t(qi) * k_heads + h) * k_d + c]));
          const double diff = std::fabs(got_v - ref_v);
          if (diff > max_abs) max_abs = diff;
          num += diff * diff;
          den += ref_v * ref_v;
        }
      }
    }
    const double err = den > 1e-12 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("[sinks spark-splitk] %-10s %-16s rel_l2=%.5f max_abs=%.6f\n", name, case_names[ci], err, max_abs);
    if (extreme_case[ci]) require(max_abs < 0.03, "spark split-K extreme(+20) max_abs exceeded tolerance");
    else require(err < tol, "spark split-K attn_sinks oracle exceeded tolerance");
  }
}

}  // namespace

int main() {
  return test_gpu::run("magi2_attn_sinks_oracle", [] {
    const test_gpu::VramScope vram;
    const gpu::Facts facts = gpu::read(0);
    test_dense_sinks(facts, attn::Path::mma_int8_f16, "mma_int8_f16", 1.0e-2f);
    test_dense_sinks(facts, attn::Path::mma_int8, "mma_int8", 1.5e-2f);
    if (facts.has_fp8) test_dense_sinks(facts, attn::Path::mma_fp8, "mma_fp8", 1.0e-2f);
    if (facts.has_fp4) test_dense_sinks(facts, attn::Path::mma_fp4, "mma_fp4", 2.0e-2f);

    test_spark_splitk_sinks(facts, attn::Path::mma_int8, "mma_int8", 1.5e-2f);
    if (facts.has_fp8) test_spark_splitk_sinks(facts, attn::Path::mma_fp8, "mma_fp8", 1.0e-2f);
    if (facts.has_fp4) test_spark_splitk_sinks(facts, attn::Path::mma_fp4, "mma_fp4", 2.0e-2f);

    vram.check_clean("magi2_attn_sinks_oracle");
  });
}
