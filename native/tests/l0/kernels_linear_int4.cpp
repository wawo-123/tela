#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

void test_synthetic_shapes(bool break_lora, bool break_nibble, bool fast = false) {
  struct Case {
    const char* name;
    int m, n, k, r, g;
    bool bias;
  };
  const std::vector<Case> cases =
      fast ? std::vector<Case>{{"g64_tiny_odd_k", 1, 64, 64, 64, 64, false},
                               {"g128_rank32", 17, 128, 256, 32, 128, true},
                               {"g256_tiny", 17, 128, 256, 32, 256, false}}
           : std::vector<Case>{{"g64_tiny_odd_k", 1, 64, 64, 64, 64, false},
                               {"g64_odd_k192", 17, 136, 192, 64, 64, true},
                               {"g64_rank32", 64, 256, 256, 32, 64, false},
                               {"g128_tiny", 1, 128, 128, 64, 128, false},
                               {"g128_non_mult", 131, 256, 512, 64, 128, true},
                               {"g128_dit_qkv", 145, 512, 5376, 64, 128, false},
                               {"g128_rank32", 64, 256, 256, 32, 128, false},
                               {"g256_tiny", 1, 128, 256, 32, 256, false},
                               {"g256_non_mult", 131, 256, 512, 32, 256, true},
                               {"g256_dit_qkv", 145, 512, 5376, 32, 256, false},
                               {"g256_rank0", 65, 256, 512, 0, 256, false}};
  Rng rng{42};
  for (const auto& c : cases) {
    const Int4HostWeight hw = test_gpu::make_int4_weight(rng, c.n, c.k, c.r, c.g, c.bias);
    const auto x_host = test_gpu::rand_bf16_g4(rng, sz(c.m, c.k));
    std::vector<int> rows;
    const int n_check = std::min(c.m, 6);
    for (int ri = 0; ri < n_check; ++ri) rows.push_back((ri * (c.m - 1)) / std::max(1, n_check - 1));
    const double max_rel = test_gpu::run_int4_oracle(hw, x_host, c.m, linear::Path::base, rows, break_lora, break_nibble);
    std::printf("  [synthetic %-14s] m=%-4d n=%-4d k=%-4d r=%-2d g=%-3d rel_l2=%.3e\n", c.name, c.m, c.n, c.k, c.r, c.g, max_rel);
    require(max_rel < 6.0e-3, std::string("synthetic oracle mismatch on ") + c.name + ": rel_l2=" + std::to_string(max_rel));
  }
}

void test_fused_ops(bool break_swiglu_quant, bool fast = false) {
  Rng rng{1337};
  const std::vector<int> grps = fast ? std::vector<int>{128} : std::vector<int>{128, 64};
  for (int grp : grps) {
    const double rel = test_gpu::check_int4_dual_swiglu(rng, linear::Path::base, fast ? 33 : 133, 160, fast ? 256 : 512, 64, grp);
    std::printf("  [DualSwiGLU g=%-3d] rel_l2=%.3e\n", grp, rel);
    require(rel < 5.0e-3, "DualSwiGLU mismatch");
  }

  const std::size_t gate_diffs = test_gpu::check_int4_gate(rng, linear::Path::base, fast ? 33 : 160, 256, fast ? 256 : 512, 64, 128, 0);
  std::printf("  [multiply_gate g=128] bit_diffs=%zu / %zu\n", gate_diffs, sz(fast ? 33 : 160, 256) * 2u);
  require(gate_diffs == 0, "multiply_gate bit mismatch");

  for (int grp : grps) {
    const auto p = test_gpu::check_int4_quantize_norm(rng, linear::Path::base, 0, fast ? 33 : 135, 256, fast ? 512 : 5376, 64, grp);
    std::printf("  [quantize_norm g=%-3d] q_code_diffs=%d / %zu | lora_t_rel=%.3e\n", grp, p.q_diffs, p.q_bytes, p.t_rel);
    require(p.q_big_diffs == 0 && p.q_diffs <= static_cast<int>(p.q_bytes / 10000u), "quantize_norm code mismatch");
    require(p.t_rel < 2.0e-3, "quantize_norm lora_t mismatch");
  }

  for (int grp : grps) {
    const int n = 32, k = 256;
    const auto res = test_gpu::rand_f32_g4(rng, sz(n, k));
    const DeviceBuf<float> res_dev(res);
    DeviceBuf<std::uint8_t> qw_dev(sz(n, k / 2));
    DeviceBuf<__half> ws_dev(sz(n, k / grp));
    linear::int4::quantize_residual_weight(res_dev.ptr, n, k, 0.90f, qw_dev.ptr, ws_dev.ptr, 0, grp);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto qw_h = qw_dev.download();

    int mismatches = 0;
    std::vector<double> blk(sz(grp));
    for (int r = 0; r < n; ++r) {
      for (int g = 0; g < k / grp; ++g) {
        for (int j = 0; j < grp; ++j) blk[sz(j)] = static_cast<double>(res[sz(r, k) + sz(g * grp + j)]);
        test_gpu::hadamard_f64(blk.data(), grp);
        double pm = 0.0, nm = 0.0;
        for (int j = 0; j < grp; ++j) {
          pm = std::max(pm, blk[sz(j)]);
          nm = std::max(nm, -blk[sz(j)]);
        }
        const double s = test_gpu::scalar_f64(__float2half_rn(static_cast<float>(std::clamp(std::max(pm / 7.0, nm / 8.0) * 0.90, 1e-7, 65504.0))));
        for (int j = 0; j < grp; ++j) {
          const int col = g * grp + j;
          const int q_ref = static_cast<int>(std::clamp(std::lrint(blk[sz(j)] / s), -8L, 7L));
          const int q_got = test_gpu::unpack_s4(qw_h[sz(r, k / 2) + sz(col >> 1)], col & 1);
          if (std::abs(q_ref - q_got) > 1) ++mismatches;
        }
      }
    }
    std::printf("  [quantize_residual_weight g=%-3d] mismatches=%d\n", grp, mismatches);
    require(mismatches == 0, "quantize_residual_weight mismatch");
  }

  {
    const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::base, fast ? 33 : 145, 256, 256, 128, 64, 64, 128, break_swiglu_quant);
    std::printf("  [multiply_swiglu_quantize g=128] q_diffs=%zu s_diffs=%zu lora_t_rel=%.3e fc2_y_rel=%.3e\n",
                p.q_diffs, p.s_diffs, p.t_rel, p.y_rel);
    require(p.q_diffs == 0 && p.s_diffs == 0, "multiply_swiglu_quantize code/scale mismatch");
    require(p.t_rel < 2.0e-3 && p.y_rel < 1.0e-3, "multiply_swiglu_quantize lora_t/fc2 mismatch");
  }

  // Regression for the sm_75 staged BF16->FP16 conversion: DiT residuals reach +-2e5 while FP16 tops out at
  // 65504, so the staged int4 path must keep the tile finite instead of feeding Inf into the MMA.
  if (linear::swiglu_quant_supported(linear::Format::int4, linear::Path::base, 128)) {
    const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::base, fast ? 33 : 145, 256, 256, 128, 64, 64,
                                                       128, false, 2.0e5);
    std::printf("  [wide_range int4 g=128] lora_t_rel=%.3e fc2_y_rel=%.3e\n", p.t_rel, p.y_rel);
    require(std::isfinite(p.t_rel) && std::isfinite(p.y_rel), "wide-range int4 staging produced non-finite output");
  }

  if (linear::swiglu_quant_supported(linear::Format::int4, linear::Path::base, 256)) {
    const std::vector<int> r_list = fast ? std::vector<int>{32} : std::vector<int>{32, 0};
    for (int r_fc1 : r_list) {
      const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::base, fast ? 33 : 277, 256, 256, 256, r_fc1, 32, 256);
      std::printf("  [multiply_swiglu_quantize g=256 r_fc1=%d] lora_t_rel=%.3e fc2_y_rel=%.3e\n", r_fc1, p.t_rel, p.y_rel);
      require(p.t_rel < 3.0e-3 && p.y_rel < 3.0e-3, "multiply_swiglu_quantize g=256 mismatch");
    }
  } else {
    std::printf("  [SKIP] multiply_swiglu_quantize g=256 (opt-in SMEM < %d B)\n",
                int(linear::int4::k_swiglu_quant256_smem_bytes));
  }
}

void test_real_checkpoint(const std::filesystem::path& ckpt_path, bool break_lora, bool break_nibble) {
  if (!std::filesystem::exists(ckpt_path)) {
    std::printf("  [real checkpoint] %s not found, skipping real-weight oracle\n", ckpt_path.c_str());
    return;
  }
  Safetensors st(ckpt_path);
  Rng rng{2026};
  for (const char* lname : {"blocks.0.attn.qkv_proj", "blocks.33.attn.out_proj", "blocks.24.mlp.fc1", "blocks.49.mlp.fc2"}) {
    const std::string p(lname);
    const TensorView &qw_v = st.at(p + ".q_weight"), &ws_v = st.at(p + ".w_scale"), &lu_v = st.at(p + ".lora_up");
    Int4HostWeight hw{static_cast<int>(qw_v.shape[0]), static_cast<int>(qw_v.shape[1]) * 2, static_cast<int>(lu_v.shape[1]),
                      (static_cast<int>(qw_v.shape[1]) * 2) / static_cast<int>(ws_v.shape[1]),
                      check::read<std::uint8_t>(st, p + ".q_weight"), check::read<__half>(st, p + ".w_scale"),
                      check::read<__nv_bfloat16>(st, p + ".lora_up"), check::read<__nv_bfloat16>(st, p + ".lora_down"),
                      check::read<__nv_bfloat16>(st, p + ".smooth_scale"), {}};
    const int m = 32;
    const bool is_fc2 = p.find("fc2") != std::string::npos;
    std::vector<__nv_bfloat16> x_host(sz(m, hw.k));
    for (int r = 0; r < m; ++r)
      for (int c = 0; c < hw.k; ++c)
        x_host[sz(r, hw.k) + sz(c)] = __float2bfloat16_rn(
            static_cast<float>(test_gpu::gaussian4(rng) * test_gpu::scalar_f64(hw.smooth_scale[sz(c)]) * (is_fc2 && c % 257 == 3 ? 50.0 : 1.0)));

    const double max_rel = test_gpu::run_int4_oracle(hw, x_host, m, linear::Path::base, {0, 15, 31}, break_lora, break_nibble);
    std::printf("  [real %-24s] [%5d x %5d] g=%-3d rel_l2=%.3e\n", lname, hw.n, hw.k, hw.grp, max_rel);
    require(max_rel < 3.5e-3, std::string("real oracle mismatch on ") + lname + ": rel_l2=" + std::to_string(max_rel));
  }
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_linear_int4", [&] {
    bool break_lora = false, break_nibble = false, break_sq = false, fast = false;
    const char* ckpt_env = std::getenv("H3_W4A4_CKPT");
    std::filesystem::path ckpt_path = ckpt_env ? std::filesystem::path(ckpt_env) : std::filesystem::path{};
    for (int i = 1; i < argc; ++i) {
      const std::string arg(argv[i]);
      if (arg == "--break-lora") break_lora = true;
      else if (arg == "--break-nibble") break_nibble = true;
      else if (arg == "--break-swiglu-quant") break_sq = true;
      else if (arg == "--fast") fast = true;
      else if (arg == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
    }

    std::printf("=== test_kernels_linear_int4%s%s ===\n", break_lora ? " [BREAK-LORA]" : "",
                break_nibble ? " [BREAK-NIBBLE]" : "");
    test_synthetic_shapes(break_lora, break_nibble, fast);
    if (!break_lora && !break_nibble) test_fused_ops(break_sq, fast);
    if (!ckpt_path.empty()) test_real_checkpoint(ckpt_path, break_lora, break_nibble);
  });
}
