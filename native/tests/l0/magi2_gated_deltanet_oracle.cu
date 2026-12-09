#include "check.h"
#include "core/check.h"
#include "models/qwen35/kernels/gdn.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace h3::qwen35;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

double softplus_f64(double x) {
  return x > 20.0 ? x : std::log1p(std::exp(x));
}

double sigmoid_f64(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

double silu_f64(double x) {
  return x * sigmoid_f64(x);
}

template <class T>
void require_all_finite(const std::vector<T>& v, const char* label) {
  for (std::size_t i = 0; i < v.size(); ++i) {
    const double val = check::scalar_f64(v[i]);
    if (!std::isfinite(val)) {
      throw std::runtime_error(std::string(label) + ": non-finite value at index " + std::to_string(i));
    }
  }
}

std::vector<double> conv1d_silu_f64(const std::vector<__nv_bfloat16>& x, const std::vector<float>& w,
                                    const std::vector<float>& state_in, int tokens, int channels,
                                    int conv_k, std::vector<double>& state_out) {
  std::vector<double> out(sz(tokens, channels), 0.0);
  state_out.assign(sz(conv_k - 1, channels), 0.0);
  for (int c = 0; c < channels; ++c) {
    std::vector<double> hist(static_cast<std::size_t>(conv_k - 1), 0.0);
    if (!state_in.empty()) {
      for (int j = 0; j < conv_k - 1; ++j) hist[j] = static_cast<double>(state_in[sz(j, channels) + c]);
    }
    for (int t = 0; t < tokens; ++t) {
      const double xt = check::scalar_f64(x[sz(t, channels) + c]);
      double acc = 0.0;
      for (int j = 0; j < conv_k - 1; ++j) acc += static_cast<double>(w[sz(c, conv_k) + j]) * hist[j];
      acc += static_cast<double>(w[sz(c, conv_k) + (conv_k - 1)]) * xt;
      out[sz(t, channels) + c] = silu_f64(acc);
      for (int j = 0; j < conv_k - 2; ++j) hist[j] = hist[j + 1];
      hist[conv_k - 2] = xt;
    }
    for (int j = 0; j < conv_k - 1; ++j) state_out[sz(j, channels) + c] = hist[j];
  }
  return out;
}

std::vector<double> gdn_recurrence_f64(const gdn::Shape& shape, const std::vector<__nv_bfloat16>& qkv,
                                       const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                                       const std::vector<float>& a_log, const std::vector<float>& dt_bias,
                                       const std::vector<float>& state_in, int tokens,
                                       std::vector<double>& state_out) {
  const int d = shape.head_dim;
  const int kd = shape.key_dim();
  const int qkv_d = shape.qkv_dim();
  const int vpk = shape.v_per_k();
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

  std::vector<double> out(sz(tokens, shape.value_dim()), 0.0);
  state_out.assign(shape.recurrent_state_elems(), 0.0);
  if (!state_in.empty()) {
    for (std::size_t i = 0; i < state_in.size(); ++i) state_out[i] = static_cast<double>(state_in[i]);
  }

  std::vector<double> q_norm(static_cast<std::size_t>(d));
  std::vector<double> k_norm(static_cast<std::size_t>(d));
  for (int h = 0; h < shape.v_heads; ++h) {
    const int hk = (shape.head_map == gdn::HeadMap::tiled) ? (h % shape.k_heads) : (h / vpk);
    double* S = state_out.data() + static_cast<std::size_t>(h) * d * d;
    const double neg_a = -std::exp(static_cast<double>(a_log[h]));
    const double dt_b = static_cast<double>(dt_bias[h]);

    for (int t = 0; t < tokens; ++t) {
      const __nv_bfloat16* q_ptr = qkv.data() + sz(t, qkv_d) + sz(hk, d);
      const __nv_bfloat16* k_ptr = qkv.data() + sz(t, qkv_d) + kd + sz(hk, d);
      const __nv_bfloat16* v_ptr = qkv.data() + sz(t, qkv_d) + 2 * kd + sz(h, d);

      double q_ss = 0.0, k_ss = 0.0;
      for (int i = 0; i < d; ++i) {
        const double qv = check::scalar_f64(q_ptr[i]);
        const double kv = check::scalar_f64(k_ptr[i]);
        q_ss += qv * qv;
        k_ss += kv * kv;
      }
      const double q_inv = (1.0 / std::sqrt(q_ss + static_cast<double>(shape.rms_eps))) * inv_sqrt_d;
      const double k_inv = 1.0 / std::sqrt(k_ss + static_cast<double>(shape.rms_eps));
      for (int i = 0; i < d; ++i) {
        q_norm[i] = check::scalar_f64(q_ptr[i]) * q_inv;
        k_norm[i] = check::scalar_f64(k_ptr[i]) * k_inv;
      }

      const double g_val = neg_a * softplus_f64(check::scalar_f64(a[sz(t, shape.v_heads) + h]) + dt_b);
      const double decay = std::exp(g_val);
      const double beta = sigmoid_f64(check::scalar_f64(b[sz(t, shape.v_heads) + h]));

      for (int j = 0; j < d; ++j) {
        double* s_row = S + static_cast<std::size_t>(j) * d;
        double kv_mem = 0.0;
        for (int i = 0; i < d; ++i) {
          s_row[i] *= decay;
          kv_mem += s_row[i] * k_norm[i];
        }
        const double delta = (check::scalar_f64(v_ptr[j]) - kv_mem) * beta;
        double oy = 0.0;
        for (int i = 0; i < d; ++i) {
          s_row[i] += k_norm[i] * delta;
          oy += s_row[i] * q_norm[i];
        }
        out[(sz(t, shape.v_heads) + h) * d + j] = oy;
      }
    }
  }
  return out;
}

void test_conv1d_and_norm_gated(Rng& rng) {
  const int tokens = 137;
  const int channels = 1024;
  const int conv_k = 4;
  const auto hx = test_gpu::rand_bf16_g4(rng, sz(tokens, channels), 0.7);
  const auto hw = test_gpu::rand_f32_g4(rng, sz(channels, conv_k), 0.5);
  const auto hs_in = test_gpu::rand_f32_g4(rng, sz(conv_k - 1, channels), 0.4);

  const DeviceBuf<__nv_bfloat16> dx(hx);
  const DeviceBuf<float> dw(hw), ds_in(hs_in);
  DeviceBuf<__nv_bfloat16> dout(sz(tokens, channels));
  DeviceBuf<float> ds_out(sz(conv_k - 1, channels));

  gdn::conv1d_silu(dx.ptr, dw.ptr, ds_in.ptr, ds_out.ptr, dout.ptr, tokens, channels, conv_k, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> ref_s;
  const auto ref_y = conv1d_silu_f64(hx, hw, hs_in, tokens, channels, conv_k, ref_s);
  const auto got_y = dout.download();
  const auto got_s = ds_out.download();
  require_all_finite(got_y, "conv1d_silu out");
  require_all_finite(got_s, "conv1d_silu state");
  const double rel_y = check::rel_l2(got_y, ref_y);
  const double rel_s = check::rel_l2(got_s, ref_s);
  std::printf("  [PASS] conv1d_silu L=%d C=%d -> out rel_l2=%.3e state rel_l2=%.3e\n", tokens, channels, rel_y, rel_s);
  require(rel_y < 2e-3 && rel_s < 1e-5, "conv1d_silu mismatch vs FP64 oracle");

  const int rows = 640;
  const int head_dim = 128;
  const float eps = 1e-6f;
  const auto h_nx = test_gpu::rand_bf16_g4(rng, sz(rows, head_dim), 1.2);
  const auto h_nz = test_gpu::rand_bf16_g4(rng, sz(rows, head_dim), 1.5);
  std::vector<float> h_nw(head_dim);
  for (int i = 0; i < head_dim; ++i) h_nw[i] = static_cast<float>((i % 2 == 0 ? -0.3 : 0.25) + 0.01 * (i % 7));

  const DeviceBuf<__nv_bfloat16> d_nx(h_nx), d_nz(h_nz);
  const DeviceBuf<float> d_nw(h_nw);
  DeviceBuf<__nv_bfloat16> d_nout(sz(rows, head_dim));
  gdn::rms_norm_gated_silu(d_nx.ptr, d_nz.ptr, d_nw.ptr, rows, head_dim, eps, d_nout.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> ref_norm(sz(rows, head_dim));
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int d = 0; d < head_dim; ++d) {
      const double xv = check::scalar_f64(h_nx[sz(r, head_dim) + d]);
      ss += xv * xv;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(eps));
    for (int d = 0; d < head_dim; ++d) {
      const double xv = check::scalar_f64(h_nx[sz(r, head_dim) + d]);
      const double zv = check::scalar_f64(h_nz[sz(r, head_dim) + d]);
      ref_norm[sz(r, head_dim) + d] = xv * inv * static_cast<double>(h_nw[d]) * silu_f64(zv);
    }
  }
  const auto got_norm = d_nout.download();
  require_all_finite(got_norm, "rms_norm_gated_silu");
  const double rel_norm = check::rel_l2(got_norm, ref_norm);
  std::printf("  [PASS] rms_norm_gated_silu (plain w, SiLU gate) rows=%d D=%d -> rel_l2=%.3e\n", rows, head_dim, rel_norm);
  require(rel_norm < 2e-3, "rms_norm_gated_silu mismatch vs FP64 oracle (check no +1 bias and SiLU gate)");
}

void test_prefill_case(Rng& rng, int tokens, bool extreme_gates, bool with_state_io) {
  const gdn::Shape shape{
      .k_heads = 2,
      .v_heads = 6,
      .head_dim = 128,
      .conv_k = 4,
      .rms_eps = 1e-6f,
      .head_map = gdn::HeadMap::grouped,
  };
  const int qkv_d = shape.qkv_dim();
  const auto h_qkv = test_gpu::rand_bf16_g4(rng, sz(tokens, qkv_d), 0.6);
  std::vector<__nv_bfloat16> h_a(sz(tokens, shape.v_heads));
  std::vector<__nv_bfloat16> h_b(sz(tokens, shape.v_heads));
  std::vector<float> h_alog(shape.v_heads), h_dt(shape.v_heads);

  for (int h = 0; h < shape.v_heads; ++h) {
    h_alog[h] = static_cast<float>(-1.2 + 0.35 * h);
    h_dt[h] = extreme_gates ? ((h % 2 == 0) ? 50.0f : -50.0f) : static_cast<float>(-0.5 + 0.2 * h);
  }
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < shape.v_heads; ++h) {
      if (extreme_gates) {
        const float av = (h % 2 == 0) ? 50.0f : -50.0f;
        h_a[sz(t, shape.v_heads) + h] = __float2bfloat16_rn(av);
        h_b[sz(t, shape.v_heads) + h] = __float2bfloat16_rn((t + h) % 2 == 0 ? 12.0f : -12.0f);
      } else {
        h_a[sz(t, shape.v_heads) + h] = __float2bfloat16_rn(static_cast<float>(test_gpu::gaussian4(rng) * 0.8));
        h_b[sz(t, shape.v_heads) + h] = __float2bfloat16_rn(static_cast<float>(test_gpu::gaussian4(rng) * 0.8));
      }
    }
  }

  std::vector<float> h_state_in;
  if (with_state_io) h_state_in = test_gpu::rand_f32_g4(rng, shape.recurrent_state_elems(), 0.25);

  const DeviceBuf<__nv_bfloat16> d_qkv(h_qkv), d_a(h_a), d_b(h_b);
  const DeviceBuf<float> d_alog(h_alog), d_dt(h_dt);
  const DeviceBuf<float> d_s_in(h_state_in);
  DeviceBuf<float> d_g(sz(tokens, shape.v_heads)), d_beta(sz(tokens, shape.v_heads));
  DeviceBuf<float> d_out_wy(sz(tokens, shape.value_dim())), d_out_rec(sz(tokens, shape.value_dim()));
  DeviceBuf<float> d_s_wy(with_state_io ? shape.recurrent_state_elems() : 0);
  DeviceBuf<float> d_s_rec(with_state_io ? shape.recurrent_state_elems() : 0);
  const std::size_t ws_bytes = gdn::prefill_workspace_bytes(shape, tokens);
  DeviceBuf<std::uint8_t> d_ws(ws_bytes);

  gdn::compute_gates(d_a.ptr, d_b.ptr, d_alog.ptr, d_dt.ptr, tokens, shape.v_heads, d_g.ptr, d_beta.ptr, 0);
  const __nv_bfloat16* dq = d_qkv.ptr;
  const __nv_bfloat16* dk = d_qkv.ptr + shape.key_dim();
  const __nv_bfloat16* dv = d_qkv.ptr + 2 * shape.key_dim();
  gdn::prefill(shape, dq, dk, dv, qkv_d, qkv_d, qkv_d, d_g.ptr, d_beta.ptr,
               with_state_io ? d_s_in.ptr : nullptr, with_state_io ? d_s_wy.ptr : nullptr,
               d_out_wy.ptr, tokens, 0, d_ws.ptr, ws_bytes);
  gdn::recurrent_step_fused(shape, dq, dk, dv, qkv_d, qkv_d, qkv_d, d_a.ptr, d_b.ptr, d_alog.ptr,
                            d_dt.ptr, false, with_state_io ? d_s_in.ptr : nullptr,
                            with_state_io ? d_s_rec.ptr : nullptr, d_out_rec.ptr, tokens, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> ref_s;
  const auto ref_y = gdn_recurrence_f64(shape, h_qkv, h_a, h_b, h_alog, h_dt, h_state_in, tokens, ref_s);
  const auto got_wy = d_out_wy.download();
  const auto got_rec = d_out_rec.download();
  require_all_finite(got_wy, "prefill WY out");
  require_all_finite(got_rec, "recurrent_step_fused out");

  const double rel_wy = check::rel_l2(got_wy, ref_y);
  const double rel_rec = check::rel_l2(got_rec, ref_y);
  double rel_swy = 0.0, rel_srec = 0.0;
  if (with_state_io) {
    const auto got_swy = d_s_wy.download();
    const auto got_srec = d_s_rec.download();
    require_all_finite(got_swy, "prefill WY state_out");
    require_all_finite(got_srec, "recurrent state_out");
    rel_swy = check::rel_l2(got_swy, ref_s);
    rel_srec = check::rel_l2(got_srec, ref_s);
  }
  std::printf("  [PASS] L=%-4d extreme=%d state=%d -> WY rel_l2=%.3e (S=%.3e) | Rec rel_l2=%.3e (S=%.3e)\n",
              tokens, int(extreme_gates), int(with_state_io), rel_wy, rel_swy, rel_rec, rel_srec);
  require(rel_wy < 2e-3 && rel_rec < 2e-3, "GDN output exceeds 2e-3 rel_l2 vs FP64 oracle");
  require(rel_swy < 2e-3 && rel_srec < 2e-3, "GDN state_out exceeds 2e-3 rel_l2 vs FP64 oracle");
}

void test_full_attn_helpers_and_errors(Rng& rng) {
  const int tokens = 33, q_heads = 8, head_dim = 256;
  const auto h_qg = test_gpu::rand_bf16_g4(rng, sz(tokens, q_heads * 2 * head_dim), 0.8);
  const DeviceBuf<__nv_bfloat16> d_qg(h_qg);
  DeviceBuf<__nv_bfloat16> d_q(sz(tokens, q_heads * head_dim)), d_g(sz(tokens, q_heads * head_dim));
  gdn::split_q_gate(d_qg.ptr, d_q.ptr, d_g.ptr, tokens, q_heads, head_dim, 0);
  gdn::mul_sigmoid_inplace(d_q.ptr, d_g.ptr, sz(tokens, q_heads * head_dim), 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> ref(sz(tokens, q_heads * head_dim));
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < q_heads; ++h) {
      for (int d = 0; d < head_dim; ++d) {
        const std::size_t src = (sz(t, q_heads) + h) * (2 * head_dim) + d;
        const std::size_t dst = (sz(t, q_heads) + h) * head_dim + d;
        ref[dst] = check::scalar_f64(h_qg[src]) * sigmoid_f64(check::scalar_f64(h_qg[src + head_dim]));
      }
    }
  }
  const auto got = d_q.download();
  require_all_finite(got, "split_q_gate+mul_sigmoid");
  const double rel = check::rel_l2(got, ref);
  std::printf("  [PASS] split_q_gate + mul_sigmoid_inplace -> rel_l2=%.3e\n", rel);
  require(rel < 2e-3, "split_q_gate / mul_sigmoid_inplace mismatch");

  gdn::Shape bad_shape{};
  bad_shape.k_heads = 5;
  bad_shape.v_heads = 12;
  require(!error_of([&] {
    gdn::prefill(bad_shape, d_q.ptr, d_q.ptr, d_q.ptr, 1280, 1280, 1536, nullptr, nullptr, nullptr, nullptr, d_g.ptr, 4, 0);
  }).empty(), "non-divisible v_heads/k_heads must throw");
}

}  // namespace

int main() {
  return test_gpu::run("l0_magi2_gated_deltanet_oracle", [] {
    Rng rng(0x3527B001ULL);
    test_conv1d_and_norm_gated(rng);
    for (int L : {1, 17, 1024, 2048}) {
      test_prefill_case(rng, L, false, L <= 17);
    }
    test_prefill_case(rng, 17, true, true);
    test_prefill_case(rng, 1024, true, false);
    test_full_attn_helpers_and_errors(rng);
  });
}
