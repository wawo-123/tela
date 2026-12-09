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
#include <vector>

namespace {

using namespace h3;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;

float rand_range(Rng& rng, float lo, float hi) { return lo + (hi - lo) * static_cast<float>(rng.uniform()); }

void fp64_listed_gqa_masked(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                            const std::vector<__nv_bfloat16>& v, int q_rows, int kv_rows, int heads, int kv_heads,
                            int q_tile_rows, const std::vector<std::int32_t>& offsets,
                            const std::vector<std::int32_t>& keys, bool per_head,
                            const std::vector<std::uint64_t>& tile_valid_mask, std::vector<double>& out) {
  constexpr int d = attn::head_dim;
  const int group = heads / kv_heads;
  const int q_tiles = div_up(q_rows, q_tile_rows);
  const double scale = 1.0 / std::sqrt(double(d));
  out.assign(std::size_t(q_rows) * heads * d, 0.0);

  for (int h = 0; h < heads; ++h) {
    const int kv_h = h / group;
    const std::int32_t* h_offs = per_head ? (offsets.data() + std::size_t(h) * (q_tiles + 1)) : offsets.data();
    for (int qi = 0; qi < q_rows; ++qi) {
      const int qt = qi / q_tile_rows;
      const int beg = h_offs[qt], end = h_offs[qt + 1];
      const __nv_bfloat16* qp = q.data() + (std::size_t(qi) * heads + h) * d;
      double m = -1.0e300;
      bool any = false;
      std::vector<std::pair<int, double>> active;
      for (int j = beg; j < end; ++j) {
        const int kt = keys[static_cast<std::size_t>(j)];
        const std::uint64_t mask = tile_valid_mask[static_cast<std::size_t>(kt)];
        for (int loc = 0; loc < attn::tile; ++loc) {
          const int ki = kt * attn::tile + loc;
          if (ki >= kv_rows || (((mask >> loc) & 1ULL) == 0ULL)) continue;
          const __nv_bfloat16* kp = k.data() + (std::size_t(ki) * kv_heads + kv_h) * d;
          double dot = 0.0;
          for (int c = 0; c < d; ++c) dot += double(__bfloat162float(qp[c])) * double(__bfloat162float(kp[c]));
          const double s = dot * scale;
          active.emplace_back(ki, s);
          if (!any || s > m) m = s;
          any = true;
        }
      }
      if (!any) continue;
      double denom = 0.0;
      double acc[d] = {};
      for (const auto& [ki, s] : active) {
        const double w = std::exp(s - m);
        denom += w;
        const __nv_bfloat16* vp = v.data() + (std::size_t(ki) * kv_heads + kv_h) * d;
        for (int c = 0; c < d; ++c) acc[c] += w * double(__bfloat162float(vp[c]));
      }
      double* op = out.data() + (std::size_t(qi) * heads + h) * d;
      for (int c = 0; c < d; ++c) op[c] = acc[c] / denom;
    }
  }
}

void test_validate_listed_guards() {
  const std::vector<std::int32_t> good_offs = {3, 5, 7};
  const std::vector<std::int32_t> good_keys = {99, 99, 99, 0, 2, 1, 3};
  attn::validate_listed_tiles(good_offs, good_keys, 2, 4);

  const std::vector<std::int32_t> neg_offs = {-1, 1};
  require(!error_of([&] { attn::validate_listed_tiles(neg_offs, good_keys, 1, 4); }).empty(),
          "validate_listed_tiles must reject negative offsets[0]");

  const std::vector<std::int32_t> non_mono = {2, 1, 3};
  require(!error_of([&] { attn::validate_listed_tiles(non_mono, good_keys, 2, 4); }).empty(),
          "validate_listed_tiles must reject non-monotonic offsets");

  const std::vector<std::int32_t> oob_offs = {0, 2};
  const std::vector<std::int32_t> oob_keys = {0, 4};
  require(!error_of([&] { attn::validate_listed_tiles(oob_offs, oob_keys, 1, 4); }).empty(),
          "validate_listed_tiles must reject key >= kv_tiles");

  const std::vector<std::int32_t> neg_keys = {0, -1};
  require(!error_of([&] { attn::validate_listed_tiles(oob_offs, neg_keys, 1, 4); }).empty(),
          "validate_listed_tiles must reject key < 0");
}

void test_listed_gqa_path(const gpu::Facts& facts, attn::Path path, const char* name, int q_tile_rows, bool per_head,
                          float tol) {
  constexpr int k_heads = 32, k_kv_heads = 8, k_d = attn::head_dim;
  const int q_rows = q_tile_rows * 2 + 17;
  const int kv_tiles = 6;
  const int kv_rows = kv_tiles * attn::tile - 11;
  const int q_tiles = div_up(q_rows, q_tile_rows);

  std::vector<std::uint64_t> hmask(static_cast<std::size_t>(kv_tiles), ~0ULL);
  hmask[1] = (1ULL << 48) - 1ULL;
  hmask[3] = 0x00FF00FFFF00FFFFULL;
  const int tail_rem = kv_rows - (kv_tiles - 1) * attn::tile;
  hmask[kv_tiles - 1] = (1ULL << tail_rem) - 1ULL;

  Rng rng(0xBADC0FFEULL + static_cast<std::uint64_t>(path) * 17 + static_cast<std::uint64_t>(q_tile_rows) +
          (per_head ? 100 : 0));
  std::vector<__nv_bfloat16> hq(std::size_t(q_rows) * k_heads * k_d);
  std::vector<__nv_bfloat16> hk(std::size_t(kv_rows) * k_kv_heads * k_d);
  std::vector<__nv_bfloat16> hv(std::size_t(kv_rows) * k_kv_heads * k_d);
  for (__nv_bfloat16& x : hq) x = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
  for (int ki = 0; ki < kv_rows; ++ki) {
    const int kt = ki / attn::tile;
    const int loc = ki % attn::tile;
    const bool valid = ((hmask[static_cast<std::size_t>(kt)] >> loc) & 1ULL) != 0ULL;
    for (int kh = 0; kh < k_kv_heads; ++kh) {
      for (int c = 0; c < k_d; ++c) {
        const std::size_t idx = (std::size_t(ki) * k_kv_heads + kh) * k_d + c;
        if (valid) {
          hk[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
          hv[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f) + ((kh & 1) ? 0.5f : -0.5f));
        } else {
          hk[idx] = __float2bfloat16(50.0f);
          hv[idx] = __float2bfloat16(100.0f);
        }
      }
    }
  }

  const int head_tables = per_head ? k_heads : 1;
  constexpr int k_shift = 5;
  std::vector<std::int32_t> hkeys(k_shift, 999);
  std::vector<std::int32_t> hoffs(std::size_t(head_tables) * (q_tiles + 1), 0);
  for (int ht = 0; ht < head_tables; ++ht) {
    hoffs[std::size_t(ht) * (q_tiles + 1)] = static_cast<std::int32_t>(hkeys.size());
    for (int qt = 0; qt < q_tiles; ++qt) {
      if (qt == 1 && !per_head) {
        hkeys.push_back(1);
        hkeys.push_back(3);
        hkeys.push_back(kv_tiles - 1);
      } else if (qt == 2 && ht == 0 && !per_head) {
      } else {
        for (int kt = 0; kt < kv_tiles; ++kt) {
          if (((qt + kt + ht) & 1) == 0 || kt == 1 || kt == kv_tiles - 1) hkeys.push_back(kt);
        }
      }
      hoffs[std::size_t(ht) * (q_tiles + 1) + qt + 1] = static_cast<std::int32_t>(hkeys.size());
    }
    attn::validate_listed_tiles(
        std::span<const std::int32_t>(hoffs).subspan(std::size_t(ht) * (q_tiles + 1), static_cast<std::size_t>(q_tiles + 1)),
        hkeys, q_tiles, kv_tiles);
  }

  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(std::size_t(q_rows) * k_heads * k_d);
  DeviceBuf<std::int32_t> doffs(hoffs), dkeys(hkeys);
  DeviceBuf<std::uint64_t> dmask(hmask);
  const std::size_t ws_bytes = attn::workspace_bytes(path, q_rows, k_heads, kv_rows, k_kv_heads, attn::Keys::listed);
  DeviceBuf<std::byte> dws(ws_bytes);

  attn::Args a{};
  a.q = dq.ptr;
  a.k = dk.ptr;
  a.v = dv.ptr;
  a.rows = q_rows;
  a.kv_rows = kv_rows;
  a.heads = k_heads;
  a.kv_heads = k_kv_heads;
  a.device = gpu::device(facts);
  a.path = path;
  a.workspace = dws.ptr;
  a.workspace_bytes = ws_bytes;
  a.out = dout.ptr;
  a.tile_valid_mask = dmask.ptr;

  attn::Plan p{};
  p.keys = attn::Keys::listed;
  p.tile_offsets = doffs.ptr;
  p.tile_keys = dkeys.ptr;
  p.listed_per_head = per_head;
  p.listed_q_tile_rows = q_tile_rows;
  p.rows = {.active_rows = q_rows, .reuse = attn::Reuse::none};

  attn::attend(a, p, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<__nv_bfloat16> got = dout.download();
  std::vector<double> ref;
  fp64_listed_gqa_masked(hq, hk, hv, q_rows, kv_rows, k_heads, k_kv_heads, q_tile_rows, hoffs, hkeys, per_head, hmask,
                         ref);

  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite output in listed GQA oracle");
    const double diff = double(g) - ref[i];
    num += diff * diff;
    den += ref[i] * ref[i];
  }
  const double err = den > 1e-12 ? std::sqrt(num / den) : std::sqrt(num);
  std::printf("[listed-gqa] %-13s qtile=%-3d per_head=%d rel_l2=%.5f\n", name, q_tile_rows, int(per_head), err);
  require(err < tol, "listed GQA masked oracle exceeded tolerance");
}

}  // namespace

int main() {
  return test_gpu::run("magi2_attn_listed_gqa_oracle", [] {
    const test_gpu::VramScope vram;
    test_validate_listed_guards();
    const gpu::Facts facts = gpu::read(0);
    for (int qtile : {64, 128}) {
      for (bool per_head : {false, true}) {
        test_listed_gqa_path(facts, attn::Path::mma_int8_f16, "mma_int8_f16", qtile, per_head, 1.0e-2f);
        test_listed_gqa_path(facts, attn::Path::mma_int8, "mma_int8", qtile, per_head, 1.5e-2f);
        if (facts.has_fp8) test_listed_gqa_path(facts, attn::Path::mma_fp8, "mma_fp8", qtile, per_head, 1.0e-2f);
        if (facts.has_fp4) test_listed_gqa_path(facts, attn::Path::mma_fp4, "mma_fp4", qtile, per_head, 2.5e-2f);
      }
    }
    vram.check_clean("magi2_attn_listed_gqa_oracle");
  });
}
