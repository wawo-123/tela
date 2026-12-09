#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/conv/conv1d.h"
#include "models/magi2/kernels/mhc.h"
#include "models/magi2/kernels/patch.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using check::require;
using test_gpu::DeviceBuf;
using namespace h3::magi2::kernels;

float det_rand(std::uint64_t seed, float lo, float hi) noexcept {
  std::uint64_t z = seed + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z = z ^ (z >> 31);
  const double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ull << 53));
  return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
}

void test_mhc_sinkhorn(int n_stream, int rows, int hidden, float logit_base, float logit_spread, bool strided,
                       bool compare_f32_oracle = false) {
  const float scale = mhc_matmul_scale(n_stream, hidden);
  const int mat_elems = n_stream * n_stream;
  const int in_stride = strided ? (n_stream + n_stream + mat_elems) : mat_elems;
  const int h_offset = strided ? (2 * n_stream) : 0;
  constexpr int k_iters = 20;
  constexpr float k_eps = 1e-12f;

  std::vector<float> h_buf(static_cast<std::size_t>(rows) * static_cast<std::size_t>(in_stride), 0.0f);
  std::vector<float> bias(static_cast<std::size_t>(mat_elems));
  const float alpha_val = 1.0f / scale;

  for (int i = 0; i < mat_elems; ++i)
    bias[static_cast<std::size_t>(i)] = det_rand(100u + i, -0.5f * logit_spread, 0.5f * logit_spread);
  for (int t = 0; t < rows; ++t) {
    for (int i = 0; i < mat_elems; ++i) {
      float v = logit_base + det_rand(static_cast<std::uint64_t>(t * 131 + i + n_stream * 17), -logit_spread, logit_spread);
      if (t == 0 && i == 0) v = logit_base + logit_spread;
      if (t == 0 && i == mat_elems - 1) v = logit_base - logit_spread;
      h_buf[static_cast<std::size_t>(t) * static_cast<std::size_t>(in_stride) + static_cast<std::size_t>(h_offset + i)] =
          v;
    }
  }

  DeviceBuf<float> d_h(h_buf.size()), d_alpha(1), d_bias(bias.size()), d_out(static_cast<std::size_t>(rows) * mat_elems);
  d_h.upload(h_buf);
  d_alpha.upload(std::vector<float>{alpha_val});
  d_bias.upload(bias);

  mhc_sinkhorn_knopp_affine(d_h.ptr + h_offset, d_alpha.ptr, d_bias.ptr, d_out.ptr, rows, n_stream, scale, k_iters,
                            k_eps, nullptr, strided ? in_stride : 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<float> got = d_out.download();

  std::vector<double> ref(got.size(), 0.0);
  for (int t = 0; t < rows; ++t) {
    if (compare_f32_oracle) {
      std::vector<float> m(static_cast<std::size_t>(mat_elems));
      float h_max = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < mat_elems; ++i) {
        const float x = h_buf[static_cast<std::size_t>(t) * static_cast<std::size_t>(in_stride) +
                              static_cast<std::size_t>(h_offset + i)];
        const float h = (alpha_val * scale) * x + bias[static_cast<std::size_t>(i)];
        m[static_cast<std::size_t>(i)] = h;
        h_max = std::max(h_max, h);
      }
      for (float& v : m) v = std::exp(v - h_max);
      for (int it = 0; it < k_iters; ++it) {
        for (int j = 0; j < n_stream; ++j) {
          float cs = 0.0f;
          for (int i = 0; i < n_stream; ++i) cs += m[static_cast<std::size_t>(i * n_stream + j)];
          for (int i = 0; i < n_stream; ++i) m[static_cast<std::size_t>(i * n_stream + j)] /= (cs + k_eps);
        }
        for (int i = 0; i < n_stream; ++i) {
          float rs = 0.0f;
          for (int j = 0; j < n_stream; ++j) rs += m[static_cast<std::size_t>(i * n_stream + j)];
          for (int j = 0; j < n_stream; ++j) m[static_cast<std::size_t>(i * n_stream + j)] /= (rs + k_eps);
        }
      }
      for (int i = 0; i < mat_elems; ++i)
        ref[static_cast<std::size_t>(t) * static_cast<std::size_t>(mat_elems) + static_cast<std::size_t>(i)] =
            static_cast<double>(m[static_cast<std::size_t>(i)]);
    } else {
      std::vector<double> m(static_cast<std::size_t>(mat_elems));
      double h_max = -std::numeric_limits<double>::infinity();
      for (int i = 0; i < mat_elems; ++i) {
        const double x = static_cast<double>(
            h_buf[static_cast<std::size_t>(t) * static_cast<std::size_t>(in_stride) +
                  static_cast<std::size_t>(h_offset + i)]);
        const double h = static_cast<double>(alpha_val) * static_cast<double>(scale) * x +
                         static_cast<double>(bias[static_cast<std::size_t>(i)]);
        m[static_cast<std::size_t>(i)] = h;
        h_max = std::max(h_max, h);
      }
      for (double& v : m) v = std::exp(v - h_max);
      for (int it = 0; it < k_iters; ++it) {
        for (int j = 0; j < n_stream; ++j) {
          double cs = 0.0;
          for (int i = 0; i < n_stream; ++i) cs += m[static_cast<std::size_t>(i * n_stream + j)];
          for (int i = 0; i < n_stream; ++i) m[static_cast<std::size_t>(i * n_stream + j)] /= (cs + 1e-12);
        }
        for (int i = 0; i < n_stream; ++i) {
          double rs = 0.0;
          for (int j = 0; j < n_stream; ++j) rs += m[static_cast<std::size_t>(i * n_stream + j)];
          for (int j = 0; j < n_stream; ++j) m[static_cast<std::size_t>(i * n_stream + j)] /= (rs + 1e-12);
        }
      }
      for (int i = 0; i < mat_elems; ++i)
        ref[static_cast<std::size_t>(t) * static_cast<std::size_t>(mat_elems) + static_cast<std::size_t>(i)] =
            m[static_cast<std::size_t>(i)];
    }
  }

  for (float v : got) require(std::isfinite(v) && v >= 0.0f, "sinkhorn output non-finite or negative");
  const double err = check::rel_l2(got, ref);
  std::printf("  mhc_sinkhorn n=%d rows=%d base=%.0f spread=%.0f strided=%d rel_l2=%.3e\n", n_stream, rows, logit_base,
              logit_spread, strided ? 1 : 0, err);
  require(err < 1e-5, "sinkhorn rel_l2 exceeded 1e-5");

  if (!compare_f32_oracle) {
    for (int t = 0; t < rows; ++t) {
      for (int i = 0; i < n_stream; ++i) {
        double rs = 0.0;
        double cs = 0.0;
        for (int j = 0; j < n_stream; ++j) {
          rs += got[static_cast<std::size_t>(t * mat_elems + i * n_stream + j)];
          cs += got[static_cast<std::size_t>(t * mat_elems + j * n_stream + i)];
        }
        require(std::fabs(rs - 1.0) < 1e-5, "sinkhorn row sum not doubly-stochastic");
        require(std::fabs(cs - 1.0) < 1e-5, "sinkhorn col sum not doubly-stochastic");
      }
    }
  }
}

void test_mhc_sigmoid_and_connect(int n_stream, int rows, int hidden) {
  const float scale = mhc_matmul_scale(n_stream, hidden);
  std::vector<float> h_pre_in(static_cast<std::size_t>(rows) * n_stream);
  std::vector<float> h_post_in(static_cast<std::size_t>(rows) * n_stream);
  std::vector<float> bias_pre(static_cast<std::size_t>(n_stream));
  std::vector<float> bias_post(static_cast<std::size_t>(n_stream));
  const float alpha_pre = 0.7f;
  const float alpha_post = 1.3f;

  for (int i = 0; i < n_stream; ++i) {
    bias_pre[static_cast<std::size_t>(i)] = det_rand(300u + i, -1.0f, 1.0f);
    bias_post[static_cast<std::size_t>(i)] = det_rand(400u + i, -1.0f, 1.0f);
  }
  for (std::size_t i = 0; i < h_pre_in.size(); ++i) {
    h_pre_in[i] = det_rand(500u + i, -120.0f, 120.0f);
    h_post_in[i] = det_rand(900u + i, -120.0f, 120.0f);
  }

  DeviceBuf<float> d_hpre_in(h_pre_in.size()), d_hpost_in(h_post_in.size());
  DeviceBuf<float> d_apre(1), d_apost(1), d_bpre(n_stream), d_bpost(n_stream);
  DeviceBuf<float> d_hpre(h_pre_in.size()), d_hpost(h_post_in.size());
  d_hpre_in.upload(h_pre_in);
  d_hpost_in.upload(h_post_in);
  d_apre.upload(std::vector<float>{alpha_pre});
  d_apost.upload(std::vector<float>{alpha_post});
  d_bpre.upload(bias_pre);
  d_bpost.upload(bias_post);

  mhc_sigmoid_affine(d_hpre_in.ptr, d_apre.ptr, d_bpre.ptr, d_hpre.ptr, rows, n_stream, scale, 1.0f, nullptr);
  mhc_sigmoid_affine(d_hpost_in.ptr, d_apost.ptr, d_bpost.ptr, d_hpost.ptr, rows, n_stream, scale, 2.0f, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<float> got_pre = d_hpre.download();
  const std::vector<float> got_post = d_hpost.download();
  std::vector<double> ref_pre(got_pre.size()), ref_post(got_post.size());
  for (int t = 0; t < rows; ++t) {
    for (int i = 0; i < n_stream; ++i) {
      const std::size_t idx = static_cast<std::size_t>(t * n_stream + i);
      ref_pre[idx] = 1.0 / (1.0 + std::exp(-(double(alpha_pre) * double(scale) * double(h_pre_in[idx]) +
                                             double(bias_pre[static_cast<std::size_t>(i)]))));
      ref_post[idx] = 2.0 / (1.0 + std::exp(-(double(alpha_post) * double(scale) * double(h_post_in[idx]) +
                                              double(bias_post[static_cast<std::size_t>(i)]))));
    }
  }
  require(check::rel_l2(got_pre, ref_pre) < 1e-6, "mhc_sigmoid_affine h_pre mismatch");
  require(check::rel_l2(got_post, ref_post) < 1e-6, "mhc_sigmoid_affine h_post mismatch");

  std::vector<__nv_bfloat16> x(static_cast<std::size_t>(rows) * n_stream * hidden);
  std::vector<__nv_bfloat16> sub_out(static_cast<std::size_t>(rows) * hidden);
  std::vector<float> h_res(static_cast<std::size_t>(rows) * n_stream * n_stream);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16_rn(det_rand(2000u + i, -2.0f, 2.0f));
  for (std::size_t i = 0; i < sub_out.size(); ++i) sub_out[i] = __float2bfloat16_rn(det_rand(8000u + i, -2.0f, 2.0f));
  for (std::size_t i = 0; i < h_res.size(); ++i) h_res[i] = det_rand(12000u + i, 0.0f, 0.5f);

  DeviceBuf<__nv_bfloat16> d_x(x.size()), d_sub_in(sub_out.size()), d_sub_out(sub_out.size()), d_next(x.size());
  DeviceBuf<float> d_hres(h_res.size());
  d_x.upload(x);
  d_sub_out.upload(sub_out);
  d_hres.upload(h_res);

  mhc_apply_hpre(d_hpre.ptr, d_x.ptr, d_sub_in.ptr, rows, n_stream, hidden, nullptr);
  mhc_hyper_connect(d_x.ptr, d_sub_out.ptr, d_hpost.ptr, d_hres.ptr, d_next.ptr, rows, n_stream, hidden, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<__nv_bfloat16> got_in = d_sub_in.download();
  const std::vector<__nv_bfloat16> got_next = d_next.download();

  std::vector<double> ref_in(got_in.size(), 0.0), ref_next(got_next.size(), 0.0);
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < hidden; ++c) {
      double acc = 0.0;
      for (int i = 0; i < n_stream; ++i) {
        acc += double(got_pre[static_cast<std::size_t>(t * n_stream + i)]) *
               double(__bfloat162float(x[static_cast<std::size_t>((t * n_stream + i) * hidden + c)]));
      }
      ref_in[static_cast<std::size_t>(t * hidden + c)] = acc;
      for (int i = 0; i < n_stream; ++i) {
        double y = double(got_post[static_cast<std::size_t>(t * n_stream + i)]) *
                   double(__bfloat162float(sub_out[static_cast<std::size_t>(t * hidden + c)]));
        for (int j = 0; j < n_stream; ++j) {
          y += double(h_res[static_cast<std::size_t>((t * n_stream + i) * n_stream + j)]) *
               double(__bfloat162float(x[static_cast<std::size_t>((t * n_stream + j) * hidden + c)]));
        }
        ref_next[static_cast<std::size_t>((t * n_stream + i) * hidden + c)] = y;
      }
    }
  }
  const double err_in = check::rel_l2(got_in, ref_in);
  const double err_next = check::rel_l2(got_next, ref_next);
  std::printf("  mhc_connect  n=%d rows=%d hidden=%d apply_hpre=%.3e hyper_connect=%.3e\n", n_stream, rows, hidden,
              err_in, err_next);
  require(err_in < 5e-3, "mhc_apply_hpre rel_l2 exceeded 5e-3");
  require(err_next < 5e-3, "mhc_hyper_connect rel_l2 exceeded 5e-3");

  const std::string alias_err = check::error_of(
      [&] { mhc_hyper_connect(d_x.ptr, d_sub_out.ptr, d_hpost.ptr, d_hres.ptr, d_x.ptr, rows, n_stream, hidden, nullptr); });
  require(!alias_err.empty(), "mhc_hyper_connect must reject dst == res aliasing");
}

void test_swiglu7() {
  constexpr int k_rows = 37;
  constexpr int k_cols = 1280;
  std::vector<__nv_bfloat16> interleaved(static_cast<std::size_t>(k_rows) * 2u * k_cols);
  std::vector<__nv_bfloat16> gate(static_cast<std::size_t>(k_rows) * k_cols);
  std::vector<__nv_bfloat16> up(static_cast<std::size_t>(k_rows) * k_cols);
  std::vector<double> ref(static_cast<std::size_t>(k_rows) * k_cols);

  for (std::size_t i = 0; i < ref.size(); ++i) {
    float gv = det_rand(30000u + i * 2u, -100.0f, 100.0f);
    float uv = det_rand(30001u + i * 2u, -100.0f, 100.0f);
    if (i == 0) { gv = -100.0f; uv = 100.0f; }
    if (i == 1) { gv = 100.0f; uv = -100.0f; }
    if (i == 2) { gv = 0.0f; uv = 0.0f; }
    const __nv_bfloat16 gb = __float2bfloat16_rn(gv);
    const __nv_bfloat16 ub = __float2bfloat16_rn(uv);
    interleaved[i * 2u] = gb;
    interleaved[i * 2u + 1u] = ub;
    gate[i] = gb;
    up[i] = ub;

    const double g = static_cast<double>(__bfloat162float(gb));
    const double u = static_cast<double>(__bfloat162float(ub));
    const double xg = std::min(g, 7.0);
    const double xu = std::clamp(u, -7.0, 7.0);
    const double swish = (xg < -50.0) ? 0.0 : (xg / (1.0 + std::exp(-1.702 * xg)));
    ref[i] = swish * (xu + 1.0);
  }

  DeviceBuf<__nv_bfloat16> d_in(interleaved.size()), d_gate(gate.size()), d_up(up.size()), d_out_i(ref.size()),
      d_out_s(ref.size());
  d_in.upload(interleaved);
  d_gate.upload(gate);
  d_up.upload(up);

  swiglu7_interleaved(d_in.ptr, d_out_i.ptr, k_rows, 2 * k_cols, nullptr);
  swiglu7_split(d_gate.ptr, d_up.ptr, d_out_s.ptr, k_rows, k_cols, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got_i = d_out_i.download();
  const auto got_s = d_out_s.download();
  for (std::size_t i = 0; i < ref.size(); ++i) {
    require(std::isfinite(__bfloat162float(got_i[i])), "swiglu7_interleaved non-finite");
    require(std::isfinite(__bfloat162float(got_s[i])), "swiglu7_split non-finite");
  }
  const double err_i = check::rel_l2(got_i, ref);
  const double err_s = check::rel_l2(got_s, ref);
  std::printf("  swiglu7      interleaved=%.3e split=%.3e\n", err_i, err_s);
  require(err_i < 5e-3, "swiglu7_interleaved rel_l2 exceeded 5e-3");
  require(err_s < 5e-3, "swiglu7_split rel_l2 exceeded 5e-3");

  const std::string odd_err =
      check::error_of([&] { swiglu7_interleaved(d_in.ptr, d_out_i.ptr, k_rows, 2 * k_cols + 1, nullptr); });
  require(!odd_err.empty(), "swiglu7_interleaved must reject odd in_cols");
}

void test_patch_block_gate_sinusoid_snake() {
  {
    constexpr int k_c = 4, k_t = 2, k_h = 4, k_w = 6;
    std::vector<float> src(static_cast<std::size_t>(k_c * k_t * k_h * k_w));
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i + 1);
    DeviceBuf<float> d_src(src.size()), d_tok(src.size()), d_back(src.size());
    d_src.upload(src);
    patchify_3d_f32(d_src.ptr, d_tok.ptr, k_c, k_t, k_h, k_w, 1, 2, 2, nullptr);
    unpatchify_3d_f32(d_tok.ptr, d_back.ptr, k_c, k_t, k_h, k_w, 1, 2, 2, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    require(check::rel_l2(d_back.download(), src) == 0.0, "patchify_3d/unpatchify_3d round-trip mismatch");
  }

  {
    constexpr int k_t = 9, k_h = 5, k_w = 5, k_cols = 16;
    const BlockWindowSpec spec{k_t, k_h, k_w, 8, 4, 4, 2, 2, 2, 0, 64};
    const BlockWindowCsr csr = build_block_window_csr(spec);
    std::vector<float> src(static_cast<std::size_t>(csr.video_tokens) * k_cols);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i + 1);
    DeviceBuf<float> d_src(src.size()), d_pad(static_cast<std::size_t>(csr.padded_video_tokens) * k_cols),
        d_back(src.size());
    d_src.upload(src);
    block_reorder_pad_f32(d_src.ptr, d_pad.ptr, k_t, k_h, k_w, 8, 4, 4, k_cols, nullptr);
    block_unreorder_unpad_f32(d_pad.ptr, d_back.ptr, k_t, k_h, k_w, 8, 4, 4, k_cols, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    require(check::rel_l2(d_back.download(), src) == 0.0, "block_reorder_pad round-trip mismatch");
  }

  {
    constexpr int k_rows = 16, k_heads = 24, k_hd = 128;
    std::vector<__nv_bfloat16> x(static_cast<std::size_t>(k_rows * k_heads * k_hd));
    std::vector<__nv_bfloat16> g(static_cast<std::size_t>(k_rows * k_heads));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16_rn(det_rand(50000u + i, -2.0f, 2.0f));
    for (std::size_t i = 0; i < g.size(); ++i) g[i] = __float2bfloat16_rn(det_rand(60000u + i, -4.0f, 4.0f));
    DeviceBuf<__nv_bfloat16> d_x(x.size()), d_g(g.size()), d_y(x.size());
    d_x.upload(x);
    d_g.upload(g);
    apply_head_sigmoid_gate(d_x.ptr, d_g.ptr, d_y.ptr, k_rows, k_heads, k_hd, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_y.download();
    std::vector<double> ref(x.size());
    for (int r = 0; r < k_rows; ++r) {
      for (int h = 0; h < k_heads; ++h) {
        const double sg = 1.0 / (1.0 + std::exp(-double(__bfloat162float(g[static_cast<std::size_t>(r * k_heads + h)]))));
        for (int d = 0; d < k_hd; ++d) {
          const std::size_t idx = static_cast<std::size_t>((r * k_heads + h) * k_hd + d);
          ref[idx] = double(__bfloat162float(x[idx])) * sg;
        }
      }
    }
    require(check::rel_l2(got, ref) < 5e-3, "apply_head_sigmoid_gate rel_l2 exceeded 5e-3");
  }

  {
    constexpr int k_rows = 8, k_dim = 64;
    std::vector<float> pos = {0.0f, 0.125f, 0.5f, 0.875f, 0.999f, 1.0f, 0.25f, 0.75f};
    DeviceBuf<float> d_pos(k_rows), d_emb(static_cast<std::size_t>(k_rows) * k_dim);
    d_pos.upload(pos);
    sinusoidal_embedding_1d(d_pos.ptr, d_emb.ptr, k_rows, k_dim, nullptr, 1000.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_emb.download();
    std::vector<double> ref(got.size(), 0.0);
    constexpr int k_half = k_dim / 2;
    for (int r = 0; r < k_rows; ++r) {
      for (int j = 0; j < k_half; ++j) {
        const double freq = std::exp(-std::log(10000.0) * double(j) / double(k_half));
        const double ang = double(pos[static_cast<std::size_t>(r)]) * 1000.0 * freq;
        ref[static_cast<std::size_t>(r * k_dim + j)] = std::cos(ang);
        ref[static_cast<std::size_t>(r * k_dim + k_half + j)] = std::sin(ang);
      }
    }
    require(check::rel_l2(got, ref) < 1e-5, "sinusoidal_embedding_1d rel_l2 exceeded 1e-5");
  }

  {
    constexpr int k_rows = 32, k_cols = 128;
    std::vector<float> x(static_cast<std::size_t>(k_rows) * k_cols);
    std::vector<float> a(k_cols), inv_b(k_cols);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = det_rand(70000u + i, -3.0f, 3.0f);
    for (int c = 0; c < k_cols; ++c) {
      const float la = det_rand(71000u + c, -1.5f, 1.5f);
      const float lb = det_rand(72000u + c, -1.5f, 1.5f);
      a[static_cast<std::size_t>(c)] = std::exp(la);
      inv_b[static_cast<std::size_t>(c)] = 1.0f / (std::exp(lb) + 1e-9f);
    }
    DeviceBuf<float> d_x(x.size()), d_a(k_cols), d_ib(k_cols), d_y(x.size());
    d_x.upload(x);
    d_a.upload(a);
    d_ib.upload(inv_b);
    const h3::kernels::Seq1d sx{d_x.ptr, k_rows, k_cols, 0, 1};
    const h3::kernels::Seq1d sy{d_y.ptr, k_rows, k_cols, 0, 1};
    h3::kernels::snake1d(sx, d_a.ptr, sy, nullptr, d_ib.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_y.download();
    std::vector<double> ref(x.size());
    for (int r = 0; r < k_rows; ++r) {
      for (int c = 0; c < k_cols; ++c) {
        const std::size_t idx = static_cast<std::size_t>(r * k_cols + c);
        const double sn = std::sin(double(a[static_cast<std::size_t>(c)]) * double(x[idx]));
        ref[idx] = double(x[idx]) + double(inv_b[static_cast<std::size_t>(c)]) * sn * sn;
      }
    }
    require(check::rel_l2(got, ref) < 1e-5, "snake_beta1d rel_l2 exceeded 1e-5");
  }
}

}  // namespace

int main() {
  return check::run("magi2_mhc_sinkhorn_swiglu7_oracle", [] {
    test_mhc_sinkhorn(4, 65, 3072, 0.0f, 1.0f, false);
    test_mhc_sinkhorn(4, 65, 3072, 120.0f, 1.0f, true);
    test_mhc_sinkhorn(4, 65, 3072, -120.0f, 1.0f, true);
    test_mhc_sinkhorn(4, 65, 3072, 0.0f, 120.0f, true, true);
    test_mhc_sinkhorn(8, 33, 3072, 0.0f, 1.0f, false);
    test_mhc_sinkhorn(8, 33, 3072, 120.0f, 1.0f, true);
    test_mhc_sinkhorn(8, 33, 3072, -120.0f, 1.0f, true);
    test_mhc_sinkhorn(8, 33, 3072, 0.0f, 120.0f, true, true);
    test_mhc_sigmoid_and_connect(4, 17, 3072);
    test_mhc_sigmoid_and_connect(8, 9, 513);
    test_swiglu7();
    test_patch_block_gate_sinusoid_snake();
  });
}
