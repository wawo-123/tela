#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "kernels/linear/linear.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int8DeviceWeight;
using test_gpu::Rng;
using test_gpu::compare_parity;
using test_gpu::download_vec;
using test_gpu::make_int4_weight;
using test_gpu::rand_bf16;
using test_gpu::rand_f32;
using test_gpu::scalar_f64;
using test_gpu::sz;

template <class Ex, class Fn>
void expect_throw(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const Ex&) {
    threw = true;
  }
  require(threw, msg);
}

std::vector<__half> rand_f16(Rng& rng, std::size_t n, double scale = 0.5) {
  std::vector<__half> out(n);
  for (auto& v : out) v = __float2half_rn(static_cast<float>(scale * rng.gaussian()));
  return out;
}

template <class X, class W = float>
std::vector<float> cpu_norm_ref(const std::vector<X>& x, int rows, int cols, float eps, bool center_mean,
                                const std::vector<W>* w = nullptr, const std::vector<W>* b = nullptr,
                                const std::vector<float>* shift = nullptr,
                                const std::vector<float>* scale = nullptr) {
  std::vector<float> ref(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    double mean = 0.0;
    if (center_mean) {
      for (int c = 0; c < cols; ++c) mean += scalar_f64(x[sz(r, cols) + c]);
      mean /= cols;
    }
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = scalar_f64(x[sz(r, cols) + c]) - mean;
      ss += d * d;
    }
    const double inv = 1.0 / std::sqrt(ss / cols + eps);
    for (int c = 0; c < cols; ++c) {
      double v = (scalar_f64(x[sz(r, cols) + c]) - mean) * inv * (w ? scalar_f64((*w)[c]) : 1.0);
      if (b) v += scalar_f64((*b)[c]);
      if (scale) v *= (1.0 + (*scale)[c]);
      if (shift) v += (*shift)[c];
      ref[sz(r, cols) + c] = static_cast<float>(v);
    }
  }
  return ref;
}

void test_tensor_and_scope() {
  nn::Tensor<__nv_bfloat16> empty_t{nullptr, 16, 64};
  require(!empty_t.empty() && !empty_t.has_data(), "measure tensor empty vs has_data");
  auto sl = empty_t.slice(4, 8);
  require(sl.data == nullptr && sl.rows == 8 && sl.cols == 64, "measure-safe slice");
  expect_throw<std::out_of_range>([&] { (void)empty_t.slice(12, 8); }, "Tensor::slice OOB must throw");

  auto v = empty_t.view_as<float>(16, 32);
  require(v.rows == 16 && v.cols == 32 && v.bytes() == empty_t.bytes(), "view_as exact bytes");
  expect_throw<std::invalid_argument>([&] { (void)empty_t.view_as<float>(16, 33); },
                                      "view_as bad bytes must throw");

  nn::Ctx mc = nn::Ctx::measure();
  require(mc.is_measuring(), "Ctx::measure must be measuring");
  {
    auto s1 = mc.scope();
    auto a = mc.alloc<__nv_bfloat16>(16, 64);
    require(a.data == nullptr && a.rows == 16 && a.cols == 64, "measure alloc returns null with shape");
    {
      auto s2 = mc.scope();
      (void)mc.alloc<float>(32, 64);
      require(mc.peak_bytes > 0, "peak_bytes advances");
    }
    require(mc.scratch.offset == 16u * 64u * 2u, "inner scope rewinds");
  }
  require(mc.scratch.offset == 0 && mc.total_bytes() >= 16u * 64u * 2u + 32u * 64u * 4u,
          "outer scope keeps peak");

  {
    auto s1 = mc.scope();
    (void)mc.alloc<__nv_bfloat16>(8, 64);
    auto s2 = mc.scope();
    (void)mc.alloc<__nv_bfloat16>(8, 64);
    s1.rewind();
    expect_throw<std::logic_error>([&] { s2.rewind(); }, "out-of-order Scope::rewind must throw");
  }
}

void test_coded_tensor_metadata() {
  std::vector<std::byte> dummy(1 << 20);
  auto c_int4 = nn::CodedTensor::at(linear::Format::int4, linear::Path::base, dummy.data(), 32, 256, 256, 32, 0);
  require(c_int4.scale_stride == 32 && c_int4.group_size == 256 && c_int4.rank == 32, "int4 CodedTensor::at");
  auto s_int4 = c_int4.slice(8, 16);
  require(s_int4.rows == 16 &&
              static_cast<std::uint8_t*>(s_int4.codes) == static_cast<std::uint8_t*>(c_int4.codes) + 8 * 128 &&
              s_int4.group_scale == c_int4.group_scale + 8 && s_int4.lora_t == c_int4.lora_t + 8 * 32,
          "int4 CodedTensor::slice offsets");
  expect_throw<std::invalid_argument>([&] { (void)c_int4.slice(4, 8); },
                                      "int4 CodedTensor::slice misaligned r0 must throw");

  auto c_w4a8 = nn::CodedTensor::at(linear::Format::int4, linear::Path::w4a8, dummy.data(), 32, 256, 256, 32, 0);
  auto s_w4a8 = c_w4a8.slice(16, 8);
  require(static_cast<std::int8_t*>(s_w4a8.codes) == static_cast<std::int8_t*>(c_w4a8.codes) + 16 * 256,
          "w4a8 CodedTensor::slice uses r0 * cols");

  auto c_nvfp4 = nn::CodedTensor::at(linear::Format::nvfp4, linear::Path::base, dummy.data(), 32, 256, 16, 32, 16);
  require(c_nvfp4.hadamard == 16 && c_nvfp4.view().hadamard == 16 && c_nvfp4.block_scale != nullptr &&
              c_nvfp4.lora_t != nullptr,
          "nvfp4 CodedTensor preserves hadamard and pointers");
  expect_throw<std::invalid_argument>([&] { (void)c_nvfp4.slice(0, 16); },
                                      "nvfp4 CodedTensor::slice must throw");

  linear::Weight w_nvfp4{.rows = 256, .cols = 256, .rank = 32, .hadamard = 16};
  require(nn::detail::needs_qnorm_tmp(linear::Format::nvfp4, linear::Path::base, w_nvfp4),
          "nvfp4 rank>0 needs norm_tmp");
  w_nvfp4.rank = 0;
  require(!nn::detail::needs_qnorm_tmp(linear::Format::nvfp4, linear::Path::base, w_nvfp4),
          "nvfp4 rank==0 skips norm_tmp");

  linear::Weight w_r0{.rows = 256, .cols = 256, .rank = 0, .group_size = 256};
  require(!nn::detail::is_fused_int4_qnorm(linear::Format::int4, linear::Path::base, w_r0) &&
              nn::detail::needs_qnorm_tmp(linear::Format::int4, linear::Path::base, w_r0),
          "w4a4 rank==0 must allocate norm_tmp");

  auto c_int4_null = nn::CodedTensor::at(linear::Format::int4, linear::Path::base, nullptr, 32, 256, 256, 32, 0);
  expect_throw<std::invalid_argument>([&] { (void)c_int4_null.slice(4, 8); },
                                      "int4 CodedTensor::slice misaligned r0 must throw during Ctx::measure");
  require(c_int4_null.slice(8, 16).rows == 16 && c_int4_null.slice(4, 0).rows == 0,
          "int4 CodedTensor::slice allows aligned or empty slices during Ctx::measure");

  nn::Gate g_ov = nn::Gate::make({nullptr, 16, 64}, nullptr);
  g_ov.begin = 8;
  expect_throw<std::out_of_range>([&] { (void)g_ov.slice(INT_MAX, 1); },
                                  "Gate::slice must reject integer-overflowing r0");

  static constexpr __nv_bfloat16 k_dummy_bias{};
  const nn::Linear fc1_nobias{.w = {.rows = 512, .cols = 256, .rank = 32, .group_size = 256},
                              .format = linear::Format::int4, .chunk_rows = 32};
  const nn::Linear fc1_bias{.w = {.bias = &k_dummy_bias, .rows = 512, .cols = 256, .rank = 32, .group_size = 256},
                            .format = linear::Format::int4, .chunk_rows = 32};
  const nn::Linear fc2_int4{.w = {.rows = 256, .cols = 256, .rank = 32, .group_size = 256},
                            .format = linear::Format::int4, .chunk_rows = 32};
  nn::Ctx m_nobias = nn::Ctx::measure(), m_bias = nn::Ctx::measure();
  nn::Mlp{.fc1 = fc1_nobias, .fc2 = fc2_int4, .act = nn::Activation::swiglu, .chunk_rows = 32}
      .forward(m_nobias, {nullptr, 32, 256}, {nullptr, 32, 256});
  nn::Mlp{.fc1 = fc1_bias, .fc2 = fc2_int4, .act = nn::Activation::swiglu, .chunk_rows = 32}
      .forward(m_bias, {nullptr, 32, 256}, {nullptr, 32, 256});
  require(m_bias.total_bytes() > m_nobias.total_bytes(),
          "biased int4 MLP must disable fused DualSwiGLU and allocate fc1_out");
  expect_throw<std::invalid_argument>([&] {
    nn::Ctx mc = nn::Ctx::measure();
    fc2_int4.forward_coded(mc, nn::CodedTensor::at(linear::Format::int8, linear::Path::base, nullptr, 16, 256),
                           {nullptr, 16, 256});
  }, "Linear::forward_coded must reject mismatched format");
}

void test_norms_and_adds(Rng& rng, cudaStream_t stream) {
  constexpr int R = 17, C = 192;
  constexpr float eps = 1e-5f;

  const auto x_bf = rand_bf16(rng, sz(R, C), 0.5), y_bf = rand_bf16(rng, sz(R, C), 0.5);
  const auto w_bf = rand_bf16(rng, C, 0.8), b_bf = rand_bf16(rng, C, 0.2);
  const auto w_f32 = rand_f32(rng, C, 0.8), b_f32 = rand_f32(rng, C, 0.2);
  const auto x_f16 = rand_f16(rng, sz(R, C), 0.5), w_f16 = rand_f16(rng, C, 0.8), b_f16 = rand_f16(rng, C, 0.2);
  const auto x_f32 = rand_f32(rng, sz(R, C), 0.5);
  const auto shift = rand_f32(rng, C, 0.2), scale = rand_f32(rng, C, 0.2), g_f32 = rand_f32(rng, C, 0.5);

  DeviceBuf<__nv_bfloat16> d_x_bf(x_bf), d_w_bf(w_bf), d_b_bf(b_bf), d_src(y_bf);
  DeviceBuf<float> d_w_f32(w_f32), d_b_f32(b_f32), d_x_f32(x_f32), d_shift(shift), d_scale(scale), d_g(g_f32);
  DeviceBuf<__half> d_x_f16(x_f16), d_w_f16(w_f16), d_b_f16(b_f16);
  Arena scratch;
  scratch.resize(4 << 20);
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);

  auto check_out = [&](auto out_t, const std::vector<float>& ref, double tol, const char* what) {
    using T = std::remove_pointer_t<decltype(out_t.data)>;
    const auto got = download_vec<T>(out_t.data, out_t.numel(), stream);
    require(compare_parity(got.data(), ref.data(), ref.size(), true).max_abs < tol, what);
  };

  {
    auto sc = c.scope();
    check_out(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.ptr, eps}(c, {d_x_bf.ptr, R, C}),
              cpu_norm_ref(x_bf, R, C, eps, false, &w_bf), 2e-2, "RmsNorm<bf16,bf16>");

    DeviceBuf<__nv_bfloat16> d_inplace(x_bf);
    nn::RmsNorm<__nv_bfloat16, float>{d_w_f32.ptr, eps}.forward(c, {d_inplace.ptr, R, C}, {d_inplace.ptr, R, C});
    check_out(nn::Tensor<__nv_bfloat16>{d_inplace.ptr, R, C},
              cpu_norm_ref(x_bf, R, C, eps, false, &w_f32), 2e-2, "RmsNorm<bf16,float> inplace");

    check_out(nn::RmsNorm<__half, float>{d_w_f32.ptr, eps}(c, {d_x_f16.ptr, R, C}),
              cpu_norm_ref(x_f16, R, C, eps, false, &w_f32), 5e-3, "RmsNorm<half,float>");
    check_out(nn::RmsNorm<__half, __half>{nullptr, eps}(c, {d_x_f16.ptr, R, C}),
              cpu_norm_ref(x_f16, R, C, eps, false), 5e-3, "RmsNorm<half,half> non-affine");

    check_out(nn::LayerNorm<float, __nv_bfloat16>{d_w_bf.ptr, d_b_bf.ptr, eps}(c, {d_x_f32.ptr, R, C}),
              cpu_norm_ref(x_f32, R, C, eps, true, &w_bf, &b_bf), 1e-4, "LayerNorm<float,bf16>");
    check_out(nn::LayerNorm<__nv_bfloat16, float>{d_w_f32.ptr, nullptr, eps}(c, {d_x_bf.ptr, R, C}),
              cpu_norm_ref(x_bf, R, C, eps, true, &w_f32), 3e-2, "LayerNorm<bf16,float> no bias");
    check_out(nn::LayerNorm<__half, __half>{d_w_f16.ptr, d_b_f16.ptr, eps}(c, {d_x_f16.ptr, R, C}),
              cpu_norm_ref(x_f16, R, C, eps, true, &w_f16, &b_f16), 5e-3, "LayerNorm<half,half>");

    nn::AdaNorm ada_ln = nn::AdaNorm::layer(nullptr, eps, d_shift.ptr, d_scale.ptr);
    require(!ada_ln.can_fuse_quant(), "AdaNorm::layer weight==nullptr cannot fuse");
    check_out(ada_ln(c, {d_x_bf.ptr, R, C}),
              cpu_norm_ref<__nv_bfloat16, float>(x_bf, R, C, eps, true, nullptr, nullptr, &shift, &scale),
              3e-2, "AdaNorm::layer weight==nullptr");

    auto ada_res = ada_ln;
    ada_res.residual = linear::Residual{d_x_bf.ptr, d_scale.ptr};
    expect_throw<std::invalid_argument>([&] { (void)ada_res(c, {d_x_bf.ptr, R, C}); },
                                        "AdaNorm::forward with residual must throw");
  }

  DeviceBuf<__nv_bfloat16> d_dst(x_bf), d_h(x_bf);
  nn::add_inplace(c, {d_dst.ptr, R, C}, {d_src.ptr, R, C});
  std::vector<float> add_ref(sz(R, C)), gate_ref(sz(R, C));
  for (int r = 0; r < R; ++r) {
    for (int j = 0; j < C; ++j) {
      const std::size_t i = sz(r, C) + j;
      add_ref[i] = static_cast<float>(scalar_f64(x_bf[i]) + scalar_f64(y_bf[i]));
      gate_ref[i] = static_cast<float>(scalar_f64(x_bf[i]) + scalar_f64(y_bf[i]) * g_f32[j]);
    }
  }
  check_out(nn::Tensor<__nv_bfloat16>{d_dst.ptr, R, C}, add_ref, 2e-2, "nn::add_inplace");
  nn::add_gated(c, nn::Gate::make({d_h.ptr, R, C}, d_g.ptr), {d_src.ptr, R, C});
  check_out(nn::Tensor<__nv_bfloat16>{d_h.ptr, R, C}, gate_ref, 2e-2, "nn::add_gated broadcast");
}

std::vector<double> int4_effective_weight_f64(const test_gpu::Int4HostWeight& hw) {
  const int n = hw.n, k = hw.k, grp = hw.grp, groups = k / grp;
  std::vector<double> out(sz(n, k), 0.0), blk(sz(grp));
  for (int row = 0; row < n; ++row) {
    const std::uint8_t* qw_row = hw.q_weight.data() + sz(row, k / 2);
    const __half* sw_row = hw.w_scale_nk.data() + sz(row, groups);
    for (int g = 0; g < groups; ++g) {
      const double sf = scalar_f64(sw_row[g]);
      for (int j = 0; j < grp; ++j) {
        const int col = g * grp + j;
        blk[sz(j)] = double(test_gpu::unpack_s4(qw_row[col >> 1], col & 1)) * sf;
      }
      test_gpu::hadamard_f64(blk.data(), grp);
      for (int j = 0; j < grp; ++j) out[sz(row, k) + sz(g * grp + j)] = blk[sz(j)];
    }
    for (int r = 0; r < hw.rank; ++r) {
      const double u = scalar_f64(hw.lora_up[sz(row, hw.rank) + sz(r)]);
      for (int c = 0; c < k; ++c) out[sz(row, k) + sz(c)] += u * scalar_f64(hw.lora_down[sz(r, k) + sz(c)]);
    }
    for (int c = 0; c < k; ++c) out[sz(row, k) + sz(c)] /= scalar_f64(hw.smooth_scale[sz(c)]);
  }
  return out;
}

std::vector<double> adanorm_ref_f64(const std::vector<double>& x, int rows, int cols,
                                    const std::vector<__nv_bfloat16>& w_norm, float eps,
                                    const std::vector<float>& table, int stride,
                                    const std::vector<norm::Range>& ranges) {
  std::vector<double> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    const int mod = test_gpu::find_mod_host(ranges, r);
    const float* sh = table.data() + sz(mod, stride);
    const float* sc = sh + cols;
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) ss += x[sz(r, cols) + sz(c)] * x[sz(r, cols) + sz(c)];
    const double inv = 1.0 / std::sqrt(ss / double(cols) + double(eps));
    for (int c = 0; c < cols; ++c)
      out[sz(r, cols) + sz(c)] =
          x[sz(r, cols) + sz(c)] * inv * scalar_f64(w_norm[sz(c)]) * (1.0 + double(sc[c])) + double(sh[c]);
  }
  return out;
}

std::vector<double> block_ref_f64(const std::vector<__nv_bfloat16>& h_init, int rows, int h_dim, int f_dim,
                                  const std::vector<__nv_bfloat16>& w_norm, float eps,
                                  const std::vector<float>& table, const std::vector<norm::Range>& ranges,
                                  const std::vector<double>& w_lin, const std::vector<double>& w_fc1,
                                  const std::vector<double>& w_fc2) {
  const int stride = 6 * h_dim;
  std::vector<double> h(sz(rows, h_dim));
  for (std::size_t i = 0; i < h.size(); ++i) h[i] = scalar_f64(h_init[i]);
  const auto n1 = adanorm_ref_f64(h, rows, h_dim, w_norm, eps, table, stride, ranges);
  const auto y = test_gpu::gemm_ref_f64(n1.data(), w_lin.data(), rows, h_dim, h_dim);
  const auto y2 = test_gpu::gemm_ref_f64(y.data(), w_lin.data(), rows, h_dim, h_dim);
  for (int r = 0; r < rows; ++r) {
    const float* g = table.data() + sz(test_gpu::find_mod_host(ranges, r), stride) + 2 * h_dim;
    for (int c = 0; c < h_dim; ++c) h[sz(r, h_dim) + sz(c)] += y2[sz(r, h_dim) + sz(c)] * double(g[c]);
  }
  const auto n2 = adanorm_ref_f64(h, rows, h_dim, w_norm, eps, table, stride, ranges);
  const auto fc1 = test_gpu::gemm_ref_f64(n2.data(), w_fc1.data(), rows, 2 * f_dim, h_dim);
  std::vector<double> act(sz(rows, f_dim));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < f_dim; ++c)
      act[sz(r, f_dim) + sz(c)] =
          test_gpu::silu(fc1[sz(r, 2 * f_dim) + sz(c)]) * fc1[sz(r, 2 * f_dim) + sz(f_dim + c)];
  const auto fc2 = test_gpu::gemm_ref_f64(act.data(), w_fc2.data(), rows, h_dim, f_dim);
  for (int r = 0; r < rows; ++r) {
    const float* g = table.data() + sz(test_gpu::find_mod_host(ranges, r), stride) + 2 * h_dim;
    for (int c = 0; c < h_dim; ++c) h[sz(r, h_dim) + sz(c)] += fc2[sz(r, h_dim) + sz(c)] * double(g[c]);
  }
  return h;
}

void test_linear_mlp_hooks_and_formats(Rng& rng, cudaStream_t stream) {
  constexpr int R = 48, H = 256, F = 512;
  constexpr float eps = 1e-5f;

  const auto h_host = rand_bf16(rng, sz(R, H), 0.4);
  const auto wn_host = rand_bf16(rng, H, 0.9);
  const auto tbl_host = rand_f32(rng, sz(2, 6 * H), 0.15);
  const std::vector<norm::Range> ranges_host{{0, 20, 0}, {20, R, 1}};
  const DeviceBuf<__nv_bfloat16> d_wnorm(wn_host);
  const DeviceBuf<float> d_table(tbl_host);
  const DeviceBuf<norm::Range> d_ranges(ranges_host);

  nn::AdaNorm ada{d_wnorm.ptr, eps, d_table.ptr, d_table.ptr + H, 6 * H, d_ranges.ptr, 2, false, std::nullopt};
  nn::RmsNorm<__nv_bfloat16> rms{d_wnorm.ptr, eps};

  auto check_format = [&](linear::Format fmt, linear::Path path, const linear::Weight& w_lin,
                          const linear::Weight& w_fc1, const linear::Weight& w_fc2, int fused_chunk,
                          bool swiglu_quant, const std::vector<double>& ref_w1, const std::vector<double>& ref_fc1,
                          const std::vector<double>& ref_fc2, double rel_bar, const std::string& label) {
    nn::Linear lin{.w = w_lin, .format = fmt, .path = path, .chunk_rows = 24};
    nn::Mlp mlp{.fc1 = {.w = w_fc1, .format = fmt, .path = path, .chunk_rows = 24},
                .fc2 = {.w = w_fc2, .format = fmt, .path = path, .chunk_rows = 24},
                .act = nn::Activation::swiglu, .chunk_rows = 24, .fused_chunk_rows = fused_chunk,
                .swiglu_quant = swiglu_quant};

    auto run_block = [&](nn::Ctx& ctx, __nv_bfloat16* h_ptr) {
      auto s = ctx.scope();
      nn::Tensor<__nv_bfloat16> h{h_ptr, R, H};
      auto g = nn::Gate::ranged(h, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2);
      auto y = lin(ctx, ada, h);
      lin.add_to(ctx, y, g);
      mlp.add_to(ctx, ada, g);
    };

    nn::Ctx mc = nn::Ctx::measure();
    run_block(mc, nullptr);
    const std::size_t ws_bytes = mc.total_bytes();
    require(ws_bytes > 0, label + ": measure bytes must be positive");

    Arena arena;
    arena.resize(ws_bytes);
    DeviceBuf<__nv_bfloat16> d_h(h_host);
    perf::state().reset();
    nn::Ctx c = nn::Ctx::over(arena.at(0), ws_bytes, stream, {}, true);
    run_block(c, d_h.ptr);
    const auto out_h = d_h.download(stream);
    require(c.total_bytes() == ws_bytes, label + ": Ctx::over peak != Ctx::measure peak");
    const perf::Fusion& sq = perf::state().swiglu_quant;
    const char* sq_reason = sq.reason.load();
    const bool sq_hw = linear::swiglu_quant_supported(fmt, path, w_fc2.group_size);
    const char* sq_hw_tag = linear::swiglu_quant_gate_tag(linear::swiglu_quant_gate(fmt, path, w_fc2.group_size));
    const bool sq_user_off = sq.off.load() && sq_reason != nullptr && std::string(sq_reason) == "user";
    const bool sq_hw_off = sq.off.load() && sq_reason != nullptr && std::string(sq_reason) == sq_hw_tag;
    if (linear::is_quantized(fmt))
      require(sq.seen.load() && (swiglu_quant ? (sq_hw ? !sq.off.load() : sq_hw_off && !sq.warn_off.load())
                                              : sq_user_off && !sq.warn_off.load()),
              label + ": swiglu_quant perf mismatch");
    const auto ref = block_ref_f64(h_host, R, H, F, wn_host, eps, tbl_host, ranges_host, ref_w1, ref_fc1, ref_fc2);
    const auto p = compare_parity(out_h.data(), ref.data(), ref.size(), true);
    require(p.rel_l2 <= rel_bar && p.rms_ratio >= 0.95 && p.rms_ratio <= 1.05,
            label + ": FP64 oracle mismatch rel_l2=" + std::to_string(p.rel_l2) +
                " rms_ratio=" + std::to_string(p.rms_ratio));
    return out_h;
  };
  auto check_swiglu_quant_toggle = [&](linear::Format fmt, linear::Path path, const linear::Weight& w_lin,
                                       const linear::Weight& w_fc1, const linear::Weight& w_fc2,
                                       const std::vector<double>& ref_w1, const std::vector<double>& ref_fc1,
                                       const std::vector<double>& ref_fc2, double rel_bar, bool fused_bit_exact,
                                       const std::string& label) {
    const auto fused = check_format(fmt, path, w_lin, w_fc1, w_fc2, 32, true, ref_w1, ref_fc1, ref_fc2, rel_bar, label);
    const auto split = check_format(fmt, path, w_lin, w_fc1, w_fc2, 32, false, ref_w1, ref_fc1, ref_fc2, rel_bar,
                                    label + " swiglu-quant=off");
    const bool same = std::memcmp(fused.data(), split.data(), fused.size() * sizeof(__nv_bfloat16)) == 0;
    const bool expect_same = !linear::swiglu_quant_supported(fmt, path, w_fc2.group_size) || fused_bit_exact;
    require(same == expect_same, label + (expect_same
                                              ? ": fused SwiGLU-quant must stay bit-exact with the split BF16 path"
                                              : ": swiglu-quant=off must leave the fused FP32 quantize path"));
  };

  {
    const auto h_b1 = rand_bf16(rng, sz(H, H), 0.1);
    const auto h_bfc1 = rand_bf16(rng, sz(2 * F, H), 0.1);
    const auto h_bfc2 = rand_bf16(rng, sz(H, F), 0.1);
    const DeviceBuf<__nv_bfloat16> b1(h_b1), bfc1(h_bfc1), bfc2(h_bfc2);
    linear::Weight w1{.codes = b1.ptr, .rows = H, .cols = H};
    linear::Weight wf1{.codes = bfc1.ptr, .rows = 2 * F, .cols = H};
    linear::Weight wf2{.codes = bfc2.ptr, .rows = H, .cols = F};
    const auto w1_64 = test_gpu::to_f64(h_b1.data(), h_b1.size());
    const auto wf1_64 = test_gpu::to_f64(h_bfc1.data(), h_bfc1.size());
    const auto wf2_64 = test_gpu::to_f64(h_bfc2.data(), h_bfc2.size());
    check_format(linear::Format::bf16, linear::Path::base, w1, wf1, wf2, 0, true, w1_64, wf1_64, wf2_64, 1.5e-2, "BF16");

    Arena a;
    a.resize(2 << 20);
    DeviceBuf<__nv_bfloat16> dh(h_host);
    nn::Ctx c = nn::Ctx::over(a.at(0), a.capacity(), stream);
    std::vector<double> h_ref(sz(R, H));
    for (std::size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = scalar_f64(h_host[i]);
    for (auto act : {nn::Activation::gelu_tanh, nn::Activation::gelu_exact, nn::Activation::silu}) {
      nn::Mlp m{.fc1 = {.w = w1, .chunk_rows = 24}, .fc2 = {.w = w1, .chunk_rows = 24}, .act = act, .chunk_rows = 24};
      m.add_to(c, rms, {dh.ptr, R, H});
      std::vector<double> normed(sz(R, H));
      for (int r = 0; r < R; ++r) {
        double ss = 0.0;
        for (int col = 0; col < H; ++col) ss += h_ref[sz(r, H) + sz(col)] * h_ref[sz(r, H) + sz(col)];
        const double inv = 1.0 / std::sqrt(ss / double(H) + double(eps));
        for (int col = 0; col < H; ++col)
          normed[sz(r, H) + sz(col)] = h_ref[sz(r, H) + sz(col)] * inv * scalar_f64(wn_host[sz(col)]);
      }
      auto mid = test_gpu::gemm_ref_f64(normed.data(), w1_64.data(), R, H, H);
      for (double& v : mid) {
        if (act == nn::Activation::gelu_tanh)
          v = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        else if (act == nn::Activation::gelu_exact)
          v = 0.5 * v * (1.0 + std::erf(v * 0.7071067811865475));
        else
          v = test_gpu::silu(v);
      }
      const auto delta = test_gpu::gemm_ref_f64(mid.data(), w1_64.data(), R, H, H);
      for (std::size_t i = 0; i < h_ref.size(); ++i) h_ref[i] += delta[i];
    }
    const auto p_act = compare_parity(dh.download(stream).data(), h_ref.data(), h_ref.size(), true);
    require(p_act.rel_l2 <= 1.5e-2 && p_act.rms_ratio >= 0.97 && p_act.rms_ratio <= 1.03,
            "nn::Mlp GELU/SiLU FP64 oracle mismatch: rel_l2=" + std::to_string(p_act.rel_l2));
  }

  {
    const auto f_w1 = rand_f32(rng, sz(H, H), 0.1);
    const auto f_wf1 = rand_f32(rng, sz(2 * F, H), 0.1);
    const auto f_wf2 = rand_f32(rng, sz(H, F), 0.1);
    const Int8DeviceWeight w1(f_w1, H, H);
    const Int8DeviceWeight wf1(f_wf1, 2 * F, H);
    const Int8DeviceWeight wf2(f_wf2, H, F);
    const std::vector<double> w1_64(f_w1.begin(), f_w1.end()), wf1_64(f_wf1.begin(), f_wf1.end()),
        wf2_64(f_wf2.begin(), f_wf2.end());
    check_swiglu_quant_toggle(linear::Format::int8, linear::Path::base, w1.view, wf1.view, wf2.view, w1_64, wf1_64,
                              wf2_64, 3.5e-2, false, "INT8");

    Arena a;
    a.resize(4 << 20);
    DeviceBuf<__nv_bfloat16> d_h(h_host);
    nn::Tensor<__nv_bfloat16> h{d_h.ptr, R, H};
    auto gate = nn::Gate::ranged(h, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2);

    struct HookRec { int post_fc1_rows = 0, post_fc2_rows = 0, post_fc2_gate_calls = 0, tap_calls = 0, tap_rows = 0; } rec;
    auto post_fc1 = [](void* ctx, int, nn::Tensor<__nv_bfloat16> out_chunk, const nn::Gate* g,
                       nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t) {
      require(g == nullptr && !out_chunk.empty(), "post_fc1 receives out_chunk and null gate");
      static_cast<HookRec*>(ctx)->post_fc1_rows += out_chunk.rows;
    };
    auto post_fc2 = [](void* ctx, int row_begin, nn::Tensor<__nv_bfloat16> out_chunk, const nn::Gate* g,
                       nn::Tensor<const __nv_bfloat16> in_chunk, linear::Input, cudaStream_t) {
      require(out_chunk.empty() && g != nullptr && g->begin == row_begin && !in_chunk.empty(),
              "post_fc2 on gated add_to receives Gate* at row_begin and in_chunk");
      auto* r = static_cast<HookRec*>(ctx);
      r->post_fc2_rows += in_chunk.rows;
      r->post_fc2_gate_calls += 1;
    };
    auto tap_fn = [](void* ctx, int, const __nv_bfloat16* x, int rows, int, cudaStream_t) {
      require(x != nullptr && rows > 0, "tap receives live tensor");
      auto* r = static_cast<HookRec*>(ctx);
      r->tap_calls += 1;
      r->tap_rows += rows;
    };

    nn::Mlp mlp{.fc1 = {.w = wf1.view, .format = linear::Format::int8, .chunk_rows = 16},
                .fc2 = {.w = wf2.view, .format = linear::Format::int8, .chunk_rows = 16},
                .act = nn::Activation::swiglu, .chunk_rows = 16, .fused_chunk_rows = 32};
    nn::MlpHooks hooks{.tap_fc1_slot = 2, .post_fc1_pre_act = post_fc1, .post_fc2 = post_fc2,
                       .post_ctx = &rec, .post_begin = 30, .post_end = 44};

    nn::Ctx mc = nn::Ctx::measure({tap_fn, &rec, 0});
    mlp.add_to(mc, ada, nn::Gate::ranged({nullptr, R, H}, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2), hooks);
    require(rec.tap_calls == 0 && rec.post_fc1_rows == 0 && rec.post_fc2_rows == 0,
            "Ctx::measure must NOT invoke Tap or PostChunkFn");

    nn::Ctx c = nn::Ctx::over(a.at(0), a.capacity(), stream, {tap_fn, &rec, 0}, false);
    mlp.add_to(c, ada, gate, hooks);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(rec.post_fc1_rows == 14 && rec.post_fc2_rows == 14 && rec.post_fc2_gate_calls >= 1 && rec.tap_rows == 2 * R,
            "PostChunkFn clipped range and Tap counts exact");

    nn::Linear lin_i8{.w = w1.view, .format = linear::Format::int8, .chunk_rows = 16};
    DeviceBuf<__nv_bfloat16> d_h2(h_host), d_y_sub(sz(16, H));
    nn::Ctx c2 = nn::Ctx::over(a.at(0), a.capacity(), stream);
    lin_i8.add_to(c2, {d_h.ptr, R, H}, nn::Gate::make({d_h2.ptr, R, H}, d_table.ptr + 2 * H));
    auto ct = lin_i8.quantize(c2, {d_h.ptr, R, H});
    lin_i8.forward_coded(c2, ct.slice(16, 16), {d_y_sub.ptr, 16, H});
    const auto h_after = d_h.download(stream);
    const auto y_sub_ref = test_gpu::gemm_ref_f64(h_after.data() + sz(16, H), w1_64.data(), 16, H, H);
    const auto p_sub = compare_parity(d_y_sub.download(stream).data(), y_sub_ref.data(), y_sub_ref.size(), true);
    require(p_sub.rel_l2 <= 3.5e-2 && p_sub.rms_ratio >= 0.95 && p_sub.rms_ratio <= 1.05,
            "CodedTensor::slice INT8 GEMM FP64 oracle mismatch: rel_l2=" + std::to_string(p_sub.rel_l2));
  }

  {
    const auto hw1 = make_int4_weight(rng, H, H, 32, 256);
    const auto hwfc1 = make_int4_weight(rng, 2 * F, H, 32, 256);
    const auto hwfc2 = make_int4_weight(rng, H, F, 32, 256);
    const Int4DeviceWeight ow1(hw1), owfc1(hwfc1), owfc2(hwfc2);
    const auto r_w1 = int4_effective_weight_f64(hw1);
    const auto r_fc1 = int4_effective_weight_f64(hwfc1);
    const auto r_fc2 = int4_effective_weight_f64(hwfc2);
    check_swiglu_quant_toggle(linear::Format::int4, linear::Path::base, ow1.view, owfc1.view, owfc2.view, r_w1, r_fc1,
                              r_fc2, 2.0e-1, true, "W4A4-g256-r32");
    check_swiglu_quant_toggle(linear::Format::int4, linear::Path::w4a8, ow1.view, owfc1.view, owfc2.view, r_w1, r_fc1,
                              r_fc2, 5.0e-2, true, "W4A8-g256-r32");

    const auto hw_r0 = make_int4_weight(rng, H, H, 0, 256);
    Int4DeviceWeight ow_r0(hw_r0);
    ow_r0.view.lora_down = nullptr;
    check_format(linear::Format::int4, linear::Path::base, ow_r0.view, owfc1.view, owfc2.view, 32, true,
                 int4_effective_weight_f64(hw_r0), r_fc1, r_fc2, 2.0e-1, "W4A4-r0");
  }
}

void test_flash_and_cuda_graph(Rng& rng, cudaStream_t stream) {
  constexpr int R = 32, H = 256, F = 512, QH = 4, KVH = 4, HD = 64;
  constexpr float eps = 1e-5f;

  const auto qkv_host = rand_bf16(rng, sz(R, (QH + 2 * KVH) * HD), 0.3);
  const auto qn_host = rand_bf16(rng, HD, 1.0), kn_host = rand_bf16(rng, HD, 1.0);
  const DeviceBuf<__nv_bfloat16> d_qkv(qkv_host);
  const DeviceBuf<__nv_bfloat16> d_qn(qn_host), d_kn(kn_host);
  DeviceBuf<__nv_bfloat16> d_out(sz(R, QH * HD));

  nn::Ctx mc_f = nn::Ctx::measure();
  nn::attend(mc_f, nn::packed_qkv({nullptr, R, (QH + 2 * KVH) * HD}, {nullptr, R, QH * HD}, QH, KVH, HD)
                       .causal()
                       .qk_norm(d_qn.ptr, d_kn.ptr, eps));
  Arena ar;
  ar.resize(1 << 20);
  nn::Ctx cf = nn::Ctx::over(ar.at(0), ar.capacity(), stream);
  nn::attend(cf, nn::packed_qkv({d_qkv.ptr, R, (QH + 2 * KVH) * HD}, {d_out.ptr, R, QH * HD}, QH, KVH, HD)
                     .full()
                     .qk_norm(d_qn.ptr, d_kn.ptr, eps));
  const auto out_got = d_out.download(stream);
  std::vector<double> q_ref(sz(R, QH * HD)), k_ref(sz(R, KVH * HD)), v_ref(sz(R, KVH * HD));
  const int row_stride = (QH + 2 * KVH) * HD;
  auto norm_head = [&](const __nv_bfloat16* src, const std::vector<__nv_bfloat16>& w, double* dst) {
    double ss = 0.0;
    for (int d = 0; d < HD; ++d) ss += scalar_f64(src[d]) * scalar_f64(src[d]);
    const double inv = 1.0 / std::sqrt(ss / double(HD) + double(eps));
    for (int d = 0; d < HD; ++d) dst[d] = scalar_f64(src[d]) * inv * scalar_f64(w[sz(d)]);
  };
  for (int r = 0; r < R; ++r) {
    const __nv_bfloat16* row = qkv_host.data() + sz(r, row_stride);
    for (int h = 0; h < QH; ++h) norm_head(row + sz(h, HD), qn_host, q_ref.data() + sz(r, QH * HD) + sz(h, HD));
    for (int h = 0; h < KVH; ++h) {
      norm_head(row + sz(QH + h, HD), kn_host, k_ref.data() + sz(r, KVH * HD) + sz(h, HD));
      for (int d = 0; d < HD; ++d)
        v_ref[sz(r, KVH * HD) + sz(h, HD) + sz(d)] = scalar_f64(row[sz(QH + KVH + h, HD) + sz(d)]);
    }
  }
  std::vector<double> attn_ref(sz(R, QH * HD), 0.0);
  const double scale = 1.0 / std::sqrt(double(HD));
  for (int h = 0; h < QH; ++h) {
    for (int qi = 0; qi < R; ++qi) {
      double scores[R], mx = -1e300;
      for (int ki = 0; ki < R; ++ki) {
        double dot = 0.0;
        for (int d = 0; d < HD; ++d)
          dot += q_ref[sz(qi, QH * HD) + sz(h, HD) + sz(d)] * k_ref[sz(ki, KVH * HD) + sz(h, HD) + sz(d)];
        scores[ki] = dot * scale;
        mx = std::max(mx, scores[ki]);
      }
      double den = 0.0;
      for (int ki = 0; ki < R; ++ki) {
        scores[ki] = std::exp(scores[ki] - mx);
        den += scores[ki];
      }
      for (int ki = 0; ki < R; ++ki) {
        const double w = scores[ki] / den;
        for (int d = 0; d < HD; ++d)
          attn_ref[sz(qi, QH * HD) + sz(h, HD) + sz(d)] += w * v_ref[sz(ki, KVH * HD) + sz(h, HD) + sz(d)];
      }
    }
  }
  const auto p_attn = compare_parity(out_got.data(), attn_ref.data(), attn_ref.size(), true);
  require(p_attn.rel_l2 <= 1.5e-2 && p_attn.rms_ratio >= 0.97 && p_attn.rms_ratio <= 1.03,
          "nn::attend FP64 oracle mismatch: rel_l2=" + std::to_string(p_attn.rel_l2));

  const auto h_host = rand_bf16(rng, sz(R, H), 0.4);
  const DeviceBuf<__nv_bfloat16> d_wn(rand_bf16(rng, H, 0.9));
  const DeviceBuf<float> d_table(rand_f32(rng, 6 * H, 0.15));
  const DeviceBuf<norm::Range> d_ranges(std::vector<norm::Range>{{0, R, 0}});
  const Int4DeviceWeight ow1(make_int4_weight(rng, H, H, 32, 256));
  const Int4DeviceWeight owfc1(make_int4_weight(rng, 2 * F, H, 32, 256));
  const Int4DeviceWeight owfc2(make_int4_weight(rng, H, F, 32, 256));

  nn::AdaNorm ada{d_wn.ptr, eps, d_table.ptr, d_table.ptr + H, 6 * H, d_ranges.ptr, 1, false, std::nullopt};
  nn::Linear lin{.w = ow1.view, .format = linear::Format::int4, .chunk_rows = 32};
  nn::Mlp mlp{.fc1 = {.w = owfc1.view, .format = linear::Format::int4, .chunk_rows = 32},
              .fc2 = {.w = owfc2.view, .format = linear::Format::int4, .chunk_rows = 32},
              .act = nn::Activation::swiglu, .chunk_rows = 32, .fused_chunk_rows = 32};

  auto run_body = [&](nn::Ctx& ctx, __nv_bfloat16* h_ptr) {
    auto sc = ctx.scope();
    nn::Tensor<__nv_bfloat16> h{h_ptr, R, H};
    auto g = nn::Gate::ranged(h, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 1);
    auto y = lin(ctx, ada, h);
    lin.add_to(ctx, y, g);
    mlp.add_to(ctx, ada, g);
  };

  nn::Ctx mc = nn::Ctx::measure();
  run_body(mc, nullptr);
  const std::size_t ws_bytes = mc.total_bytes();
  Arena arena;
  arena.resize(ws_bytes);

  DeviceBuf<__nv_bfloat16> d_eager(h_host), d_graph(h_host);
  {
    nn::Ctx c = nn::Ctx::over(arena.at(0), ws_bytes, stream);
    run_body(c, d_eager.ptr);
  }
  const auto eager_out = d_eager.download(stream);

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  {
    gpu::StreamSyncGuard guard(stream);
    nn::Ctx c = nn::Ctx::over(arena.at(0), ws_bytes, stream);
    run_body(c, d_graph.ptr);
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  const auto graph_out = d_graph.download(stream);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  require(compare_parity(eager_out.data(), graph_out.data(), graph_out.size(), true).max_abs == 0.0,
          "CUDA Graph replay must be bit-exact with eager");
}

void test_core_raii_and_ring_lease(cudaStream_t stream) {
  auto s = gpu::Stream::create(true, true);
  auto s_hi = gpu::Stream::create(true, true, true);
  auto e = gpu::Event::create();
  require(bool(s) && bool(s_hi) && bool(e), "gpu::Stream and gpu::Event create");
  e.record(s_hi);
  e.sync();
  require(e.query(), "gpu::Event::query after sync");
  e.record(s);
  e.wait_on(stream);

  constexpr std::size_t k_piece = 4096;
  constexpr int k_count = 4;
  auto host = std::make_unique<Pinned>(k_piece * k_count);
  for (int i = 0; i < k_count; ++i) std::memset(host->data() + i * k_piece, 0x11 * (i + 1), k_piece);
  Pieces pieces = Pieces::uniform(host->data(), k_piece, k_count);
  require(pieces.copies.size() == k_count && pieces.slot_bytes == k_piece, "Pieces::uniform");

  Arena dev;
  dev.resize(k_piece * 2);
  Ring ring(pieces, 2, static_cast<std::byte*>(dev.at(0)), stream);
  ring.prefetch();
  for (int i = 0; i < k_count; ++i) {
    auto g = ring.lease(i);
    require(g.ptr != nullptr, "Ring::lease ptr");
    const auto got = download_vec<std::byte>(g.ptr, k_piece, stream);
    require(got[0] == std::byte(0x11 * (i + 1)), "Ring::lease data intact");
    if (i == 0) g.release();
  }

  PinnedUploader uploader("test_uploader", std::size_t(4) << 20, 2);
  std::vector<std::uint32_t> src(1 << 18, 0xCAFEBABEu);
  DeviceBuf<std::uint32_t> dst(src.size());
  uploader.upload(dst.ptr, src.data(), src.size() * sizeof(std::uint32_t), stream);
  uploader.drain();
  const auto got = dst.download(stream);
  require(got.front() == 0xCAFEBABEu && got.back() == 0xCAFEBABEu, "PinnedUploader upload parity");
}

}

int main() {
  return test_gpu::run("nn_primitives", [] {
    Rng rng{20261203};
    auto stream = gpu::Stream::create(true, true);
    test_tensor_and_scope();
    test_coded_tensor_metadata();
    test_norms_and_adds(rng, stream);
    test_linear_mlp_hooks_and_formats(rng, stream);
    test_flash_and_cuda_graph(rng, stream);
    test_core_raii_and_ring_lease(stream);
  });
}
