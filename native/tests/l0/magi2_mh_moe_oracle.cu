#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/moe/moe.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

using namespace h3;
namespace moe = h3::kernels::moe;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;

float rand_range(Rng& rng, float lo, float hi) { return lo + (hi - lo) * static_cast<float>(rng.uniform()); }
std::uint32_t rand_u32(Rng& rng, std::uint32_t bound) {
  return static_cast<std::uint32_t>(rng.uniform() * static_cast<double>(bound)) % bound;
}

double swiglu7_cpu(double gate, double up) {
  const double xg = std::min(gate, 7.0);
  const double xu = std::min(std::max(up, -7.0), 7.0);
  const double swish = (xg < -50.0) ? 0.0 : (xg / (1.0 + std::exp(-1.702 * xg)));
  return swish * (xu + 1.0);
}

std::int8_t decode_signmag(const std::uint8_t* packed_row, const std::uint8_t* gs_row, int k) {
  const int byte_idx = (k / 128) * 64 + (k % 64);
  const int shift = ((k % 128) / 64) * 4;
  const int nib = (packed_row[byte_idx] >> shift) & 0x0F;
  const int mag = (nib & 7) * static_cast<int>(gs_row[k / 16]);
  return static_cast<std::int8_t>((nib & 8) ? -mag : mag);
}

struct HostSignMagExperts {
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> group_scale;
  std::vector<float> channel_scale;
  std::vector<float> inv_smooth;
  int experts = 0, rows = 0, cols = 0, padded_cols = 0;

  static HostSignMagExperts random(Rng& rng, int experts, int rows, int cols, float scale_range) {
    HostSignMagExperts w;
    w.experts = experts;
    w.rows = rows;
    w.cols = cols;
    w.padded_cols = round_up(cols, 128);
    const std::size_t total_rows = std::size_t(experts) * rows;
    w.packed.assign(total_rows * static_cast<std::size_t>(w.padded_cols / 2), 0);
    w.group_scale.assign(total_rows * static_cast<std::size_t>(w.padded_cols / 16), 0);
    w.channel_scale.resize(total_rows);
    w.inv_smooth.resize(std::size_t(experts) * static_cast<std::size_t>(w.padded_cols), 1.0f);
    for (int e = 0; e < experts; ++e) {
      for (int c = 0; c < cols; ++c)
        w.inv_smooth[std::size_t(e) * static_cast<std::size_t>(w.padded_cols) + c] = rand_range(rng, 0.75f, 1.35f);
    }
    for (std::size_t r = 0; r < total_rows; ++r) {
      w.channel_scale[r] = rand_range(rng, 0.5f * scale_range, scale_range);
      std::uint8_t* pr = w.packed.data() + r * static_cast<std::size_t>(w.padded_cols / 2);
      std::uint8_t* gr = w.group_scale.data() + r * static_cast<std::size_t>(w.padded_cols / 16);
      for (int g = 0; g < w.padded_cols / 16; ++g) gr[g] = static_cast<std::uint8_t>(1 + rand_u32(rng, 12));
      for (int k = 0; k < cols; ++k) {
        const std::uint8_t nib = static_cast<std::uint8_t>(rand_u32(rng, 16));
        const int byte_idx = (k / 128) * 64 + (k % 64);
        const int shift = ((k % 128) / 64) * 4;
        pr[byte_idx] |= static_cast<std::uint8_t>(nib << shift);
      }
    }
    return w;
  }

  double weight_f64(int e, int row, int col) const {
    const std::size_t r = std::size_t(e) * rows + row;
    const std::uint8_t* pr = packed.data() + r * static_cast<std::size_t>(padded_cols / 2);
    const std::uint8_t* gr = group_scale.data() + r * static_cast<std::size_t>(padded_cols / 16);
    const double q = double(decode_signmag(pr, gr, col));
    return q * double(channel_scale[r]) *
           double(inv_smooth[std::size_t(e) * static_cast<std::size_t>(padded_cols) + col]);
  }
};

void cpu_route_sigmoid_topk(const std::vector<float>& logits, int tokens, int experts, int top_k, float weight_scale,
                            std::vector<int>& out_idx, std::vector<double>& out_w) {
  out_idx.assign(std::size_t(tokens) * top_k, 0);
  out_w.assign(std::size_t(tokens) * top_k, 0.0);
  std::vector<int> order(static_cast<std::size_t>(experts));
  for (int t = 0; t < tokens; ++t) {
    const float* row = logits.data() + std::size_t(t) * experts;
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
      return row[a] != row[b] ? (row[a] > row[b]) : (a < b);
    });
    double sum = 0.0;
    for (int r = 0; r < top_k; ++r) {
      const double x = double(row[order[static_cast<std::size_t>(r)]]);
      const double s = x >= 0.0 ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
      out_idx[std::size_t(t) * top_k + r] = order[static_cast<std::size_t>(r)];
      out_w[std::size_t(t) * top_k + r] = s;
      sum += s;
    }
    for (int r = 0; r < top_k; ++r) {
      out_w[std::size_t(t) * top_k + r] =
          (sum > 0.0) ? ((out_w[std::size_t(t) * top_k + r] / sum) * double(weight_scale)) : 0.0;
    }
  }
}

void test_router_zero_sum_and_large_experts() {
  constexpr int k_tokens = 32, k_experts = 1280, k_topk = 6;
  const moe::Shape shape{.hidden = 256, .inter = 128, .experts = k_experts, .top_k = k_topk,
                         .fmt = moe::Format::bf16, .act = moe::ActKind::swiglu7};
  Rng rng(0x1280CAFEULL);
  std::vector<float> hlogits(std::size_t(k_tokens) * k_experts);
  for (int t = 0; t < k_tokens; ++t) {
    for (int e = 0; e < k_experts; ++e) {
      hlogits[std::size_t(t) * k_experts + e] = (t < 4) ? -1000.0f : rand_range(rng, -3.0f, 3.0f);
    }
  }
  DeviceBuf<float> dlogits(hlogits), dwts(std::size_t(k_tokens) * k_topk);
  DeviceBuf<std::int32_t> didx(std::size_t(k_tokens) * k_topk);
  const std::size_t rbytes = moe::route_bytes(k_tokens, shape);
  DeviceBuf<std::byte> droute(rbytes);
  const moe::RouteWork work = moe::bind_route_work(droute.ptr, rbytes, k_tokens, shape);
  moe::topk(dlogits.ptr, nullptr, k_tokens, didx.ptr, dwts.ptr, work.counts, nullptr, shape, 4.9f);
  moe::route(didx.ptr, k_tokens, work, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<float> got_w = dwts.download();
  const std::vector<std::int32_t> got_idx = didx.download();
  std::vector<int> ref_idx;
  std::vector<double> ref_w;
  cpu_route_sigmoid_topk(hlogits, k_tokens, k_experts, k_topk, 4.9f, ref_idx, ref_w);

  for (int t = 0; t < k_tokens; ++t) {
    for (int r = 0; r < k_topk; ++r) {
      const std::size_t p = std::size_t(t) * k_topk + r;
      require(std::isfinite(got_w[p]), "non-finite router weight");
      if (t < 4) {
        require(got_w[p] == 0.0f, "zero-sum sigmoid router must emit exact 0.0");
      } else {
        require(got_idx[p] == ref_idx[p], "large-expert (>1024) router top-k index mismatch");
        require(std::fabs(double(got_w[p]) - ref_w[p]) < 1e-4, "large-expert router weight mismatch");
      }
    }
  }
  std::printf("[moe router] experts=%d zero_sum+generic_scatter OK\n", k_experts);
}

void test_mh_moe_bf16() {
  constexpr int k_heads = 12, k_dhead = 256, k_hidden = k_heads * k_dhead;
  constexpr int k_tokens = 48, k_experts = 16, k_inter = 128, k_topk = 6;
  const moe::Shape shape{.hidden = k_dhead, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                         .fmt = moe::Format::bf16, .act = moe::ActKind::swiglu7};

  Rng rng(0xBF160001ULL);
  std::vector<__nv_bfloat16> hx(std::size_t(k_tokens) * k_hidden);
  for (__nv_bfloat16& v : hx) v = __float2bfloat16(rand_range(rng, -1.5f, 1.5f));
  DeviceBuf<__nv_bfloat16> dx(hx), dout(hx.size());
  DeviceBuf<__nv_bfloat16> dact(std::size_t(k_tokens) * k_topk * k_inter);
  DeviceBuf<__nv_bfloat16> ddown(std::size_t(k_tokens) * k_topk * k_dhead);
  DeviceBuf<std::int32_t> didx(std::size_t(k_tokens) * k_topk);
  DeviceBuf<float> dwts(std::size_t(k_tokens) * k_topk);
  const std::size_t rbytes = moe::route_bytes(k_tokens, shape);
  DeviceBuf<std::byte> droute(rbytes);
  const moe::RouteWork work = moe::bind_route_work(droute.ptr, rbytes, k_tokens, shape);

  std::vector<double> ref_out(hx.size(), 0.0);
  for (int h = 0; h < k_heads; ++h) {
    std::vector<float> flog(std::size_t(k_tokens) * k_experts);
    for (float& v : flog) v = rand_range(rng, -2.0f, 2.0f);
    std::vector<__nv_bfloat16> hw_gate(std::size_t(k_experts) * k_inter * k_dhead);
    std::vector<__nv_bfloat16> hw_up(std::size_t(k_experts) * k_inter * k_dhead);
    std::vector<__nv_bfloat16> hw_down(std::size_t(k_experts) * k_dhead * k_inter);
    for (std::size_t i = 0; i < hw_gate.size(); ++i) {
      hw_gate[i] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
      hw_up[i] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
    }
    for (__nv_bfloat16& v : hw_down) v = __float2bfloat16(rand_range(rng, -0.25f, 0.25f));

    DeviceBuf<float> dlog(flog);
    DeviceBuf<__nv_bfloat16> dw_gate(hw_gate), dw_up(hw_up), dw_down(hw_down);
    moe::ExpertWeight eg{.weights = dw_gate.ptr, .rows = k_inter, .cols = k_dhead};
    moe::ExpertWeight eu{.weights = dw_up.ptr, .rows = k_inter, .cols = k_dhead};
    moe::ExpertWeight ed{.weights = dw_down.ptr, .rows = k_dhead, .cols = k_inter};

    moe::topk(dlog.ptr, nullptr, k_tokens, didx.ptr, dwts.ptr, work.counts, nullptr, shape, 1.5f);
    moe::route(didx.ptr, k_tokens, work, nullptr);
    moe::wgemm_gate_up(eg, eu, dx.ptr + h * k_dhead, k_tokens, work, dact.ptr, nullptr, nullptr, k_hidden);
    moe::wgemm_down(ed, dact.ptr, k_tokens, work, ddown.ptr, nullptr, nullptr);
    moe::combine(ddown.ptr, dwts.ptr, k_tokens, dout.ptr + h * k_dhead, nullptr, shape, k_hidden);

    std::vector<int> r_idx;
    std::vector<double> r_w;
    cpu_route_sigmoid_topk(flog, k_tokens, k_experts, k_topk, 1.5f, r_idx, r_w);
    for (int t = 0; t < k_tokens; ++t) {
      for (int r = 0; r < k_topk; ++r) {
        const int e = r_idx[std::size_t(t) * k_topk + r];
        const double rw = r_w[std::size_t(t) * k_topk + r];
        std::vector<double> act(k_inter, 0.0);
        for (int n = 0; n < k_inter; ++n) {
          double gv = 0.0, uv = 0.0;
          for (int k = 0; k < k_dhead; ++k) {
            const double xv = double(__bfloat162float(hx[std::size_t(t) * k_hidden + h * k_dhead + k]));
            gv += xv * double(__bfloat162float(hw_gate[(std::size_t(e) * k_inter + n) * k_dhead + k]));
            uv += xv * double(__bfloat162float(hw_up[(std::size_t(e) * k_inter + n) * k_dhead + k]));
          }
          act[static_cast<std::size_t>(n)] = swiglu7_cpu(gv, uv);
        }
        for (int m = 0; m < k_dhead; ++m) {
          double dv = 0.0;
          for (int n = 0; n < k_inter; ++n) {
            dv += act[static_cast<std::size_t>(n)] *
                  double(__bfloat162float(hw_down[(std::size_t(e) * k_dhead + m) * k_inter + n]));
          }
          ref_out[std::size_t(t) * k_hidden + h * k_dhead + m] += rw * dv;
        }
      }
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<__nv_bfloat16> got = dout.download();
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite bf16 mh-moe output");
    const double diff = double(g) - ref_out[i];
    num += diff * diff;
    den += ref_out[i] * ref_out[i];
  }
  const double err = std::sqrt(num / den);
  std::printf("[mh-moe bf16 12x256] rel_l2=%.5f\n", err);
  require(err < 1.5e-2, "mh-moe bf16 exceeded tolerance");
}

void test_mh_moe_int8(int group_size) {
  constexpr int k_heads = 4, k_dhead = 256, k_hidden = k_heads * k_dhead;
  constexpr int k_tokens = 40, k_experts = 16, k_inter = 128, k_topk = 6;
  const moe::Shape shape{.hidden = k_dhead, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                         .fmt = moe::Format::int8, .act = moe::ActKind::swiglu7};

  Rng rng(0x18180000ULL + static_cast<std::uint64_t>(group_size));
  std::vector<__nv_bfloat16> hx(std::size_t(k_tokens) * k_hidden);
  for (__nv_bfloat16& v : hx) v = __float2bfloat16(rand_range(rng, -1.2f, 1.2f));
  DeviceBuf<__nv_bfloat16> dx(hx), dout(hx.size());
  DeviceBuf<__nv_bfloat16> dact(std::size_t(k_tokens) * k_topk * k_inter);
  DeviceBuf<__nv_bfloat16> ddown(std::size_t(k_tokens) * k_topk * k_dhead);
  DeviceBuf<std::int32_t> didx(std::size_t(k_tokens) * k_topk);
  DeviceBuf<float> dwts(std::size_t(k_tokens) * k_topk);
  const std::size_t rbytes = moe::route_bytes(k_tokens, shape);
  DeviceBuf<std::byte> droute(rbytes);
  const moe::RouteWork work = moe::bind_route_work(droute.ptr, rbytes, k_tokens, shape);

  const int g_in = group_size > 0 ? (k_dhead / group_size) : 1;
  const int g_mid = group_size > 0 ? (k_inter / group_size) : 1;
  moe::ExpertWeight ws_probe_up{.rows = k_inter, .cols = k_dhead, .group_size = group_size};
  moe::ExpertWeight ws_probe_dn{.rows = k_dhead, .cols = k_inter, .group_size = group_size};
  const std::size_t ws_bytes = std::max(moe::wgemm_workspace_bytes(k_tokens, shape, ws_probe_up),
                                        moe::wgemm_workspace_bytes(k_tokens, shape, ws_probe_dn));
  DeviceBuf<std::byte> dws(ws_bytes);

  std::vector<double> ref_out(hx.size(), 0.0);
  for (int h = 0; h < k_heads; ++h) {
    std::vector<float> flog(std::size_t(k_tokens) * k_experts);
    for (float& v : flog) v = rand_range(rng, -2.0f, 2.0f);
    std::vector<std::int8_t> qg(std::size_t(k_experts) * k_inter * k_dhead);
    std::vector<std::int8_t> qu(std::size_t(k_experts) * k_inter * k_dhead);
    std::vector<std::int8_t> qd(std::size_t(k_experts) * k_dhead * k_inter);
    std::vector<float> sg(std::size_t(k_experts) * k_inter * g_in);
    std::vector<float> su(std::size_t(k_experts) * k_inter * g_in);
    std::vector<float> sd(std::size_t(k_experts) * k_dhead * g_mid);
    for (std::size_t i = 0; i < qg.size(); ++i) {
      qg[i] = static_cast<std::int8_t>(static_cast<int>(rand_u32(rng, 201)) - 100);
      qu[i] = static_cast<std::int8_t>(static_cast<int>(rand_u32(rng, 201)) - 100);
    }
    for (std::int8_t& v : qd) v = static_cast<std::int8_t>(static_cast<int>(rand_u32(rng, 201)) - 100);
    for (float& s : sg) s = rand_range(rng, 0.002f, 0.006f);
    for (float& s : su) s = rand_range(rng, 0.002f, 0.006f);
    for (float& s : sd) s = rand_range(rng, 0.001f, 0.004f);

    DeviceBuf<float> dlog(flog);
    DeviceBuf<std::int8_t> dqg(qg), dqu(qu), dqd(qd);
    DeviceBuf<float> dsg(sg), dsu(su), dsd(sd);

    moe::ExpertWeight eg{.weights = dqg.ptr, .channel_scale = dsg.ptr, .rows = k_inter, .cols = k_dhead,
                         .group_size = group_size};
    moe::ExpertWeight eu{.weights = dqu.ptr, .channel_scale = dsu.ptr, .rows = k_inter, .cols = k_dhead,
                         .group_size = group_size};
    moe::ExpertWeight ed{.weights = dqd.ptr, .channel_scale = dsd.ptr, .rows = k_dhead, .cols = k_inter,
                         .group_size = group_size};

    moe::topk(dlog.ptr, nullptr, k_tokens, didx.ptr, dwts.ptr, work.counts, nullptr, shape, 1.0f);
    moe::route(didx.ptr, k_tokens, work, nullptr);
    moe::wgemm_gate_up(eg, eu, dx.ptr + h * k_dhead, k_tokens, work, dact.ptr, dws.ptr, nullptr, k_hidden);
    moe::wgemm_down(ed, dact.ptr, k_tokens, work, ddown.ptr, dws.ptr, nullptr);
    moe::combine(ddown.ptr, dwts.ptr, k_tokens, dout.ptr + h * k_dhead, nullptr, shape, k_hidden);

    std::vector<int> r_idx;
    std::vector<double> r_w;
    cpu_route_sigmoid_topk(flog, k_tokens, k_experts, k_topk, 1.0f, r_idx, r_w);
    for (int t = 0; t < k_tokens; ++t) {
      for (int r = 0; r < k_topk; ++r) {
        const int e = r_idx[std::size_t(t) * k_topk + r];
        const double rw = r_w[std::size_t(t) * k_topk + r];
        std::vector<double> act(k_inter, 0.0);
        for (int n = 0; n < k_inter; ++n) {
          double gv = 0.0, uv = 0.0;
          for (int k = 0; k < k_dhead; ++k) {
            const int g = group_size > 0 ? (k / group_size) : 0;
            const double xv = double(__bfloat162float(hx[std::size_t(t) * k_hidden + h * k_dhead + k]));
            const double ws_g = double(sg[(std::size_t(e) * k_inter + n) * g_in + g]);
            const double ws_u = double(su[(std::size_t(e) * k_inter + n) * g_in + g]);
            gv += xv * double(qg[(std::size_t(e) * k_inter + n) * k_dhead + k]) * ws_g;
            uv += xv * double(qu[(std::size_t(e) * k_inter + n) * k_dhead + k]) * ws_u;
          }
          act[static_cast<std::size_t>(n)] = swiglu7_cpu(gv, uv);
        }
        for (int m = 0; m < k_dhead; ++m) {
          double dv = 0.0;
          for (int n = 0; n < k_inter; ++n) {
            const int g = group_size > 0 ? (n / group_size) : 0;
            const double ws_d = double(sd[(std::size_t(e) * k_dhead + m) * g_mid + g]);
            dv += act[static_cast<std::size_t>(n)] *
                  double(qd[(std::size_t(e) * k_dhead + m) * k_inter + n]) * ws_d;
          }
          ref_out[std::size_t(t) * k_hidden + h * k_dhead + m] += rw * dv;
        }
      }
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<__nv_bfloat16> got = dout.download();
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite int8 mh-moe output");
    const double diff = double(g) - ref_out[i];
    num += diff * diff;
    den += ref_out[i] * ref_out[i];
  }
  const double err = std::sqrt(num / den);
  std::printf("[mh-moe int8 g=%-3d] rel_l2=%.5f\n", group_size, err);
  require(err < 2.5e-2, "mh-moe int8 exceeded tolerance");
}

void test_mh_moe_w4a8_signmag(bool distinct_smooth) {
  constexpr int k_heads = 4, k_dhead = 256, k_hidden = k_heads * k_dhead;
  constexpr int k_tokens = 32, k_experts = 16, k_inter = 128, k_topk = 6;
  const moe::Shape shape{.hidden = k_dhead, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                         .fmt = moe::Format::w4a8_signmag, .act = moe::ActKind::swiglu7};

  Rng rng(distinct_smooth ? 0x4A800002ULL : 0x4A800001ULL);
  std::vector<__nv_bfloat16> hx(std::size_t(k_tokens) * k_hidden);
  for (__nv_bfloat16& v : hx) v = __float2bfloat16(rand_range(rng, -1.0f, 1.0f));
  DeviceBuf<__nv_bfloat16> dx(hx), dout(hx.size());
  DeviceBuf<__nv_bfloat16> dact(std::size_t(k_tokens) * k_topk * k_inter);
  DeviceBuf<__nv_bfloat16> ddown(std::size_t(k_tokens) * k_topk * k_dhead);
  DeviceBuf<std::int32_t> didx(std::size_t(k_tokens) * k_topk);
  DeviceBuf<float> dwts(std::size_t(k_tokens) * k_topk);
  const std::size_t rbytes = moe::route_bytes(k_tokens, shape);
  DeviceBuf<std::byte> droute(rbytes);
  const moe::RouteWork work = moe::bind_route_work(droute.ptr, rbytes, k_tokens, shape);

  moe::ExpertWeight ws_probe_up{.rows = k_inter, .cols = k_dhead, .padded_cols = k_dhead};
  moe::ExpertWeight ws_probe_dn{.rows = k_dhead, .cols = k_inter, .padded_cols = k_inter};
  const std::size_t ws_bytes = std::max(moe::wgemm_workspace_bytes(k_tokens, shape, ws_probe_up),
                                        moe::wgemm_workspace_bytes(k_tokens, shape, ws_probe_dn));
  DeviceBuf<std::byte> dws(ws_bytes);

  std::vector<double> ref_out(hx.size(), 0.0);
  for (int h = 0; h < k_heads; ++h) {
    std::vector<float> flog(std::size_t(k_tokens) * k_experts);
    for (float& v : flog) v = rand_range(rng, -2.0f, 2.0f);
    HostSignMagExperts wg = HostSignMagExperts::random(rng, k_experts, k_inter, k_dhead, 0.005f);
    HostSignMagExperts wu = HostSignMagExperts::random(rng, k_experts, k_inter, k_dhead, 0.005f);
    if (!distinct_smooth) wu.inv_smooth = wg.inv_smooth;
    HostSignMagExperts wd = HostSignMagExperts::random(rng, k_experts, k_dhead, k_inter, 0.003f);

    DeviceBuf<float> dlog(flog);
    DeviceBuf<std::uint8_t> dgp(wg.packed), dgg(wg.group_scale), dup(wu.packed), dug(wu.group_scale),
        ddp(wd.packed), ddg(wd.group_scale);
    DeviceBuf<float> dgc(wg.channel_scale), dgs(wg.inv_smooth), duc(wu.channel_scale), dus(wu.inv_smooth),
        ddc(wd.channel_scale), dds(wd.inv_smooth);

    moe::ExpertWeight eg{.weights = dgp.ptr, .group_scale = dgg.ptr, .channel_scale = dgc.ptr, .inv_smooth = dgs.ptr,
                         .rows = k_inter, .cols = k_dhead, .padded_cols = k_dhead};
    moe::ExpertWeight eu{.weights = dup.ptr, .group_scale = dug.ptr, .channel_scale = duc.ptr,
                         .inv_smooth = distinct_smooth ? dus.ptr : dgs.ptr,
                         .rows = k_inter, .cols = k_dhead, .padded_cols = k_dhead};
    moe::ExpertWeight ed{.weights = ddp.ptr, .group_scale = ddg.ptr, .channel_scale = ddc.ptr, .inv_smooth = dds.ptr,
                         .rows = k_dhead, .cols = k_inter, .padded_cols = k_inter};

    moe::topk(dlog.ptr, nullptr, k_tokens, didx.ptr, dwts.ptr, work.counts, nullptr, shape, 1.0f);
    moe::route(didx.ptr, k_tokens, work, nullptr);
    moe::wgemm_gate_up(eg, eu, dx.ptr + h * k_dhead, k_tokens, work, dact.ptr, dws.ptr, nullptr, k_hidden);
    moe::wgemm_down(ed, dact.ptr, k_tokens, work, ddown.ptr, dws.ptr, nullptr);
    moe::combine(ddown.ptr, dwts.ptr, k_tokens, dout.ptr + h * k_dhead, nullptr, shape, k_hidden);

    std::vector<int> r_idx;
    std::vector<double> r_w;
    cpu_route_sigmoid_topk(flog, k_tokens, k_experts, k_topk, 1.0f, r_idx, r_w);
    for (int t = 0; t < k_tokens; ++t) {
      for (int r = 0; r < k_topk; ++r) {
        const int e = r_idx[std::size_t(t) * k_topk + r];
        const double rw = r_w[std::size_t(t) * k_topk + r];
        std::vector<double> act(k_inter, 0.0);
        for (int n = 0; n < k_inter; ++n) {
          double gv = 0.0, uv = 0.0;
          for (int k = 0; k < k_dhead; ++k) {
            const double xv = double(__bfloat162float(hx[std::size_t(t) * k_hidden + h * k_dhead + k]));
            gv += xv * wg.weight_f64(e, n, k);
            uv += xv * wu.weight_f64(e, n, k);
          }
          act[static_cast<std::size_t>(n)] = swiglu7_cpu(gv, uv);
        }
        for (int m = 0; m < k_dhead; ++m) {
          double dv = 0.0;
          for (int n = 0; n < k_inter; ++n) dv += act[static_cast<std::size_t>(n)] * wd.weight_f64(e, m, n);
          ref_out[std::size_t(t) * k_hidden + h * k_dhead + m] += rw * dv;
        }
      }
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<__nv_bfloat16> got = dout.download();
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite w4a8_signmag mh-moe output");
    const double diff = double(g) - ref_out[i];
    num += diff * diff;
    den += ref_out[i] * ref_out[i];
  }
  const double err = std::sqrt(num / den);
  std::printf("[mh-moe w4a8_signmag distinct_smooth=%d] rel_l2=%.5f\n", int(distinct_smooth), err);
  require(err < 3.0e-2, "mh-moe w4a8_signmag exceeded tolerance");
}

}  // namespace

int main() {
  return test_gpu::run("magi2_mh_moe_oracle", [] {
    const test_gpu::VramScope vram;
    test_router_zero_sum_and_large_experts();
    test_mh_moe_bf16();
    test_mh_moe_int8(0);
    test_mh_moe_int8(64);
    test_mh_moe_int8(128);
    test_mh_moe_w4a8_signmag(false);
    test_mh_moe_w4a8_signmag(true);
    vram.check_clean("magi2_mh_moe_oracle");
  });
}
