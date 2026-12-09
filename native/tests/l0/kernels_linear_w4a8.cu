#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

void check_plain(Rng& rng, int m, int n, int k, int rank, int grp, bool with_bias, bool pattern = false) {
  const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, rank, grp, with_bias, pattern, 0.01, 0.04, 0.05, 0.3);
  const auto hx = test_gpu::rand_bf16_g4(rng, sz(m, k));
  std::vector<int> sample_rows = {0, m / 2, m - 1};
  if (m > 17) sample_rows.push_back(17);
  if (m > 129) sample_rows.push_back(129);
  const double worst = test_gpu::run_int4_oracle(hw, hx, m, linear::Path::w4a8, sample_rows);
  std::printf("  [PASS] plain M=%-4d N=%-5d K=%-5d g=%-3d r=%-2d bias=%d -> worst rel_l2=%.6f\n", m, n, k, grp, rank,
              static_cast<int>(with_bias), worst);
  require(worst < 6e-3, "w4a8 plain mismatch vs exact FP64 oracle");
}

void check_epilogues_and_norm(Rng& rng, int m, int n, int k, int rank, int grp) {
  require(test_gpu::check_int4_gate(rng, linear::Path::w4a8, m, n, k, rank, grp, 7) == 0,
          "w4a8 multiply_gate must be bit-identical to multiply + norm::gate");
  std::printf("  [PASS] multiply_gate bit-exact M=%d N=%d K=%d g=%d r=%d\n", m, n, k, grp, rank);

  const double swi_rel = test_gpu::check_int4_dual_swiglu(rng, linear::Path::w4a8, m, n, k, rank, grp);
  std::printf("  [PASS] multiply_swiglu M=%d N=%d->%d K=%d g=%d r=%d -> rel_l2=%.6f\n", m, 2 * n, n, k, grp, rank, swi_rel);
  require(swi_rel < 5e-3, "w4a8 multiply_swiglu mismatch");

  const auto np = test_gpu::check_int4_quantize_norm(rng, linear::Path::w4a8, 5, m, n, k, rank, grp);
  std::printf("  [PASS] quantize_norm+residual M=%d N=%d K=%d g=%d r=%d -> rel_l2=%.6f\n", m, n, k, grp, rank, np.y_rel);
  require(np.y_rel < 2e-3, "w4a8 quantize_norm mismatch vs reference");
}

void check_w4a8_vs_w4a4_accuracy_gain(Rng& rng) {
  const int m = 256, n = 512, k = 1024, grp = 256;
  const auto wf = test_gpu::rand_f32_g4(rng, sz(n, k), 0.05);
  const DeviceBuf<float> d_wf(wf);
  DeviceBuf<std::uint8_t> d_qw(sz(n, k / 2)), w_mem(linear::int4::weight_bytes(n, k, 0, grp));
  DeviceBuf<__half> d_ws_nk(sz(n, k / grp));
  linear::int4::quantize_residual_weight(d_wf.ptr, n, k, 0.95f, d_qw.ptr, d_ws_nk.ptr, 0, grp);

  const linear::Weight w = linear::int4::place_weight(w_mem.ptr, n, k, 0, grp);
  CUDA_CHECK(cudaMemcpy(const_cast<void*>(w.codes), d_qw.ptr, d_qw.bytes(), cudaMemcpyDeviceToDevice));
  const DeviceBuf<__nv_bfloat16> d_ones(std::vector<__nv_bfloat16>(sz(k), __float2bfloat16_rn(1.f)));
  linear::int4::prepare_weight(d_ws_nk.ptr, nullptr, d_ones.ptr, w, 0);

  std::vector<__nv_bfloat16> hx(sz(m, k));
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < k; ++c)
      hx[sz(r, k) + sz(c)] = __float2bfloat16_rn(static_cast<float>(test_gpu::gaussian4(rng) * ((c & 63) == 0 ? 4.0 : 1.0)));

  const DeviceBuf<__nv_bfloat16> dx(hx);
  DeviceBuf<std::uint8_t> cm4(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::base));
  DeviceBuf<std::uint8_t> cm8(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k, linear::Path::w4a8));
  DeviceBuf<__nv_bfloat16> dy4(sz(m, n)), dy8(sz(m, n));
  const auto c4 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, dx.ptr, m, k, cm4.ptr, 0, &w);
  linear::multiply(linear::Format::int4, linear::Path::base, c4, w, dy4.ptr, 0);
  const auto c8 = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain, dx.ptr, m, k, cm8.ptr, 0, &w);
  linear::multiply(linear::Format::int4, linear::Path::w4a8, c8, w, dy8.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto hy4 = dy4.download(), hy8 = dy8.download();
  const auto ref = test_gpu::gemm_ref_f64(hx.data(), wf.data(), 32, n, k);
  const double rel4 = test_gpu::rel_l2(hy4.data(), ref.data(), ref.size());
  const double rel8 = test_gpu::rel_l2(hy8.data(), ref.data(), ref.size());
  std::printf("  [PASS] FP32 unquantized ref error: W4A4 rel_l2=%.5f vs W4A8 rel_l2=%.5f (%.2fx lower error!)\n",
              rel4, rel8, rel4 / std::max(rel8, 1e-12));
  require(rel8 < rel4 * 0.80, "W4A8 must have dramatically lower error than W4A4 vs FP32 unquantized reference");
}


void check_swiglu_quantize_branch(Rng& rng, int m, int k_fc1, int n_half, int n_fc2, int r_fc1,
                                  const std::vector<int>& branch_ranks) {
  const Int4DeviceWeight d_fc1(test_gpu::make_int4_weight(rng, 2 * n_half, k_fc1, r_fc1, 256));
  const Int4DeviceWeight d_fc2(test_gpu::make_int4_weight(rng, n_fc2, n_half, 32, 256));
  const DeviceBuf<__nv_bfloat16> x_dev(test_gpu::rand_bf16_g4(rng, sz(m, k_fc1), 0.4));
  DeviceBuf<std::uint8_t> c1_mem(test_gpu::int4_coded_bytes(linear::Path::w4a8, m, k_fc1, r_fc1, 256));
  const linear::Coded c1 = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain, x_dev.ptr,
                                            m, k_fc1, c1_mem.ptr, 0, &d_fc1.view);

  std::vector<DeviceBuf<__nv_bfloat16>> d_mids, d_ups;
  std::vector<std::vector<__nv_bfloat16>> h_mids, h_ups;
  std::vector<linear::SwiGLUBranch> brs;
  for (int r : branch_ranks) {
    h_mids.push_back(test_gpu::rand_bf16_g4(rng, sz(m, r), 0.3));
    h_ups.push_back(test_gpu::rand_bf16_g4(rng, sz(2 * n_half, r), 0.2));
    d_mids.emplace_back(h_mids.back());
    d_ups.emplace_back(h_ups.back());
    brs.push_back({d_mids.back().ptr, d_ups.back().ptr, r});
  }

  DeviceBuf<__nv_bfloat16> fc1_base(sz(m, 2 * n_half));
  linear::multiply(linear::Format::int4, linear::Path::w4a8, c1, d_fc1.view, fc1_base.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto h_fc1 = fc1_base.download();

  std::vector<__nv_bfloat16> h_act_ref(sz(m, n_half));
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n_half; ++col) {
      double g = test_gpu::scalar_f64(h_fc1[sz(row, 2 * n_half) + col]);
      double u = test_gpu::scalar_f64(h_fc1[sz(row, 2 * n_half) + n_half + col]);
      for (std::size_t bi = 0; bi < branch_ranks.size(); ++bi) {
        const int r = branch_ranks[bi];
        const auto& mid = h_mids[bi];
        const auto& up = h_ups[bi];
        double dg = 0.0, du = 0.0;
        for (int k = 0; k < r; ++k) {
          const double mv = test_gpu::scalar_f64(mid[sz(row, r) + k]);
          dg += mv * test_gpu::scalar_f64(up[sz(col, r) + k]);
          du += mv * test_gpu::scalar_f64(up[sz(n_half + col, r) + k]);
        }
        g += dg;
        u += du;
      }
      const double sw = test_gpu::silu(g) * u;
      h_act_ref[sz(row, n_half) + col] = __float2bfloat16_rn(static_cast<float>(sw));
    }
  }

  const DeviceBuf<__nv_bfloat16> d_act_ref(h_act_ref);
  DeviceBuf<__nv_bfloat16> d_act_fus(sz(m, n_half)), y_ref(sz(m, n_fc2)), y_fus(sz(m, n_fc2));
  DeviceBuf<std::uint8_t> c_ref_mem(test_gpu::int4_coded_bytes(linear::Path::w4a8, m, n_half, 32, 256));
  DeviceBuf<std::uint8_t> c_fus_mem(test_gpu::int4_coded_bytes(linear::Path::w4a8, m, n_half, 32, 256));
  DeviceBuf<float> scratch_f32(sz(m, n_half / 256) * 32);

  const linear::Coded c_ref = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                               d_act_ref.ptr, m, n_half, c_ref_mem.ptr, 0, &d_fc2.view);
  linear::multiply(linear::Format::int4, linear::Path::w4a8, c_ref, d_fc2.view, y_ref.ptr, 0);

  const linear::Coded c_fus = linear::w4a8::multiply_swiglu_quantize(
      c1, d_fc1.view, d_fc2.view, c_fus_mem.ptr, scratch_f32.ptr, 0, brs.data(), int(brs.size()), d_act_fus.ptr);
  linear::multiply(linear::Format::int4, linear::Path::w4a8, c_fus, d_fc2.view, y_fus.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const double act_rel = test_gpu::rel_l2(d_act_fus.download(), h_act_ref);
  const double y_rel = test_gpu::rel_l2(y_fus.download(), y_ref.download());
  std::printf("  [PASS] multiply_swiglu_quantize+branch M=%d n_br=%zu r_fc1=%d -> act_rel=%.3e y_rel=%.3e\n", m,
              branch_ranks.size(), r_fc1, act_rel, y_rel);
  DeviceBuf<std::uint8_t> c_fus_ref_mem(test_gpu::int4_coded_bytes(linear::Path::w4a8, m, n_half, 32, 256));
  const linear::Coded c_fus_ref = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                                   d_act_fus.ptr, m, n_half, c_fus_ref_mem.ptr, 0, &d_fc2.view);
  DeviceBuf<__nv_bfloat16> y_fus_ref(sz(m, n_fc2));
  linear::multiply(linear::Format::int4, linear::Path::w4a8, c_fus_ref, d_fc2.view, y_fus_ref.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const double quant_rel = test_gpu::rel_l2(y_fus.download(), y_fus_ref.download());
  std::printf("    (quant_parity_rel=%.3e)\n", quant_rel);
  require(act_rel < 5e-3 && quant_rel < 1e-3 && y_rel < 1.5e-2, "w4a8 multiply_swiglu_quantize+branch mismatch vs unfused reference");
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_linear_w4a8", [&] {
    bool fast = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    Rng rng(0x57413438ULL);
    if (fast) {
      for (int m : {1, 17}) check_plain(rng, m, 256, 512, 32, 256, false, m == 17);
      check_plain(rng, 33, 256, 256, 32, 64, true);
      check_epilogues_and_norm(rng, 33, 256, 256, 32, 256);
      if (linear::swiglu_quant_supported(linear::Format::int4, linear::Path::w4a8, 256)) {
        const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::w4a8, 33, 256, 256, 256, 32, 32, 256);
        require(p.q_diffs == 0 && p.y_rel < 1e-3, "w4a8 fast multiply_swiglu_quantize mismatch");
        check_swiglu_quantize_branch(rng, 33, 256, 256, 256, 32, {32});
      }
      return;
    }
    for (int m : {1, 17, 255, 513}) check_plain(rng, m, 256, 512, 32, 256, false, m == 17);
    check_plain(rng, 4096, 512, 512, 32, 256, true);
    check_plain(rng, 131, 9216, 3072, 32, 256, false);
    check_plain(rng, 131, 3072, 3072, 32, 256, true);
    check_plain(rng, 65, 16384, 3072, 32, 256, false);
    check_plain(rng, 65, 3072, 8192, 32, 256, false);
    check_plain(rng, 145, 512, 512, 64, 128, false);
    check_plain(rng, 145, 512, 320, 32, 64, true);
    check_plain(rng, 145, 512, 512, 0, 256, false);
    check_epilogues_and_norm(rng, 145, 512, 512, 32, 256);
    check_epilogues_and_norm(rng, 145, 512, 512, 64, 128);
    check_epilogues_and_norm(rng, 73, 256, 320, 32, 64);

    if (linear::swiglu_quant_supported(linear::Format::int4, linear::Path::w4a8, 256)) {
      for (int r_fc1 : {32, 0}) {
        const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::w4a8, 277, 512, 512, 256, r_fc1, 32, 256);
        std::printf("  [PASS] multiply_swiglu_quantize g=256 r_fc1=%d -> q_diffs=%zu y_rel=%.3e\n", r_fc1, p.q_diffs, p.y_rel);
        require(p.q_diffs == 0 && p.y_rel < 1e-3, "w4a8 multiply_swiglu_quantize mismatch");
      }

      check_swiglu_quantize_branch(rng, 277, 512, 512, 256, 32, {32});
      check_swiglu_quantize_branch(rng, 277, 512, 512, 256, 0, {16, 48});
    } else {
      std::printf("  [SKIP] multiply_swiglu_quantize g=256 (opt-in SMEM < 100992 B)\n");
    }
    check_w4a8_vs_w4a4_accuracy_gain(rng);
  });
}
