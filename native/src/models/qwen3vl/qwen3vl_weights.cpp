#include "models/qwen3vl/qwen3vl.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/common/hessian.h"
#include "models/common/quantize.h"
#include "models/qwen3vl/kernels/qwen3vl_kernels.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::text_encoder {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_align = 256;
static_assert(k_align == LayerTable::k_align_bytes);
constexpr int k_pack_threads = 12;
constexpr std::array<char, 8> k_w4_magic = {'H', '3', 'T', 'E', 'W', '4', 'G', '3'};
constexpr std::uint64_t k_w4_version = 5;
constexpr std::array<char, 8> k_comfy_nvfp4_magic = {'H', '3', 'T', 'E', 'N', 'V', '4', 'C'};
constexpr std::uint64_t k_comfy_nvfp4_version = 1;
constexpr std::size_t k_cache_free_headroom_bytes = std::size_t(4) << 30;
constexpr std::array<std::string_view, 1> k_empty_root = {""};

using detail::release_checkpoint_pages;

std::optional<KeyPrefix> detect_key_prefix(const Safetensors& st) {
  if (st.has("model.language_model.layers.0.input_layernorm.weight")) return KeyPrefix::model_language_model;
  if (st.has("model.layers.0.input_layernorm.weight")) return KeyPrefix::model;
  return std::nullopt;
}

std::string_view lm_root_of(KeyPrefix prefix) noexcept {
  return prefix == KeyPrefix::model_language_model ? "model.language_model." : "model.";
}

struct Job {
  std::byte* to;
  const std::byte* from;
  std::size_t bytes;
};

struct W4Job {
  const std::int8_t* src;
  std::uint8_t* codes;
  std::uint16_t* params;
  int rows, cols;
};

struct W4A8PrepJob {
  const __half* src_scale = nullptr;
  __half* dst_scale = nullptr;
  const __nv_bfloat16* src_lora_down = nullptr;
  const __nv_bfloat16* src_smooth = nullptr;
  __nv_bfloat16* dst_lora_down = nullptr;
  int rows = 0, cols = 0, groups = 0, rank = 0;
};

struct FusedProjSpec {
  const char* suffix;
  int rows, cols;
};

std::array<FusedProjSpec, 4> fused_projs(const Config& cfg) noexcept {
  return {{
      {"self_attn.qkv_proj", cfg.qkv_rows(), cfg.hidden},
      {"self_attn.o_proj", cfg.hidden, cfg.q_dim()},
      {"mlp.gate_up_proj", 2 * cfg.ffn, cfg.hidden},
      {"mlp.down_proj", cfg.hidden, cfg.ffn},
  }};
}

std::vector<const char*> lm_norm_suffixes(const Config& cfg) {
  std::vector<const char*> out = {"input_layernorm.weight", "post_attention_layernorm.weight"};
  if (cfg.has_qk_norm) {
    out.push_back("self_attn.q_norm.weight");
    out.push_back("self_attn.k_norm.weight");
  }
  return out;
}

struct Nvfp4ScaleJob {
  const std::byte* src_linear;
  std::uint8_t* dst_packed;
  int rows, cols;
};

struct ComfyCodeSlice {
  const std::uint8_t* src;
  std::uint8_t* dst;
  std::size_t bytes;
};

struct ComfyScaleJob {
  const std::uint8_t* src_swizzled;
  std::uint32_t* dst_packed;
  int src_rows, cols, dst_row_offset, dst_total_rows;
  float scale_ratio;
};

struct PreScaleJob {
  const __nv_bfloat16* src;
  __nv_bfloat16* dst;
  int cols;
};

bool is_native_nvfp4_checkpoint(const Safetensors& checkpoint) {
  const auto prefix = detect_key_prefix(checkpoint);
  if (!prefix) return false;
  const std::string key = std::string(lm_root_of(*prefix)) + "layers.0.self_attn.qkv_proj";
  return quant::has_quant_blocks(checkpoint, quant::Format::nvfp4, key, k_empty_root);
}

float read_scalar_f32(const Safetensors& ckpt, const std::string& name) {
  const TensorView& tv = ckpt.at(name);
  if (tv.dtype != Dtype::f32 || tv.bytes != sizeof(float) ||
      !(tv.shape.empty() || (tv.shape.size() == 1 && tv.shape[0] == 1))) {
    throw std::runtime_error(ckpt.path().string() + ": " + name + " must be scalar F32");
  }
  float v = 0.0f;
  std::memcpy(&v, tv.data, sizeof(v));
  return v;
}

void run_w4a8_prep_job(const W4A8PrepJob& j) {
  for (int r = 0; r < j.rows; ++r) {
    const __half* src = j.src_scale + std::size_t(r) * j.groups;
    for (int g = 0; g < j.groups; ++g) j.dst_scale[std::size_t(g) * j.rows + r] = src[g];
  }
  if (j.rank > 0 && j.dst_lora_down && j.src_lora_down && j.src_smooth) {
    std::vector<float> inv_sm(static_cast<std::size_t>(j.cols));
    for (int c = 0; c < j.cols; ++c) inv_sm[static_cast<std::size_t>(c)] = 1.0f / detail::bf16_to_f32(j.src_smooth[c]);
    for (int r = 0; r < j.rank; ++r) {
      const __nv_bfloat16* src = j.src_lora_down + std::size_t(r) * j.cols;
      __nv_bfloat16* dst = j.dst_lora_down + std::size_t(r) * j.cols;
      for (int c = 0; c < j.cols; ++c)
        dst[c] = detail::f32_to_bf16(detail::bf16_to_f32(src[c]) * inv_sm[static_cast<std::size_t>(c)]);
    }
  }
}

template <class Fn>
void run_parallel(int num_threads, std::size_t count, Fn&& fn) {
  std::atomic<std::size_t> next = 0;
  std::vector<std::jthread> threads;
  threads.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&] {
      for (std::size_t i; (i = next++) < count;) fn(i);
    });
  }
}

bool should_pin_host(std::size_t bytes) {
  if (os::prefers_nvme_spill(bytes)) return false;
  if (bytes > os::host_pin_limit_bytes()) return false;
  const os::HostMemInfo mem = os::host_mem_info();
  if (mem.total_bytes == 0) return true;
  const std::size_t available = mem.effective_available_bytes();
  constexpr std::size_t k_reserve_bytes = std::size_t(40) << 30;
  return mem.total_bytes > bytes + k_reserve_bytes && available > bytes + (std::size_t(8) << 30);
}

class Placer {
 public:
  Placer(std::vector<std::byte*> bases, const Safetensors* checkpoint = nullptr)
      : bases_(std::move(bases)), ends_(bases_.size(), 0), checkpoint_(checkpoint), copies_(bases_.size()) {}

  std::byte* operator()(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                        std::initializer_list<std::int64_t> shape) {
    return place_at(slot, round_up(ends_[slot], k_align), name, bytes, dtype, shape);
  }

  std::byte* append(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                    std::initializer_list<std::int64_t> shape) {
    return place_at(slot, ends_[slot], name, bytes, dtype, shape);
  }

  std::byte* reserve(int slot, std::size_t bytes) {
    const std::size_t at = round_up(ends_[slot], k_align);
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  std::byte* reserve_cont(int slot, std::size_t bytes) {
    const std::size_t at = ends_[slot];
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  const Safetensors* checkpoint() const { return checkpoint_; }
  std::size_t end(int slot) const { return ends_[slot]; }
  const std::vector<Job>& jobs() const { return jobs_; }
  std::vector<std::vector<Copy>> take_copies() { return std::move(copies_); }

 private:
  std::byte* place_at(int slot, std::size_t at, const std::string& name, std::size_t bytes, Dtype dtype,
                      std::initializer_list<std::int64_t> shape) {
    ends_[slot] = at + bytes;
    std::byte* to = bases_[slot] ? bases_[slot] + at : nullptr;
    if (checkpoint_) {
      const TensorView& tensor = expect_tensor(*checkpoint_, name, dtype, shape);
      if (to) {
        jobs_.push_back({to, tensor.data, bytes});
      } else {
        auto& list = copies_[slot];
        if (!list.empty() && list.back().host + list.back().bytes == tensor.data &&
            list.back().offset + list.back().bytes == at)
          list.back().bytes += bytes;
        else
          list.push_back({tensor.data, at, bytes});
      }
    }
    return to;
  }

  std::vector<std::byte*> bases_;
  std::vector<std::size_t> ends_;
  const Safetensors* checkpoint_;
  std::vector<Job> jobs_;
  std::vector<std::vector<Copy>> copies_;
};

const __nv_bfloat16* bf16s(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(
      at(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16, {std::int64_t(count)}));
}

const __nv_bfloat16* bf16s_append(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(
      at.append(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16, {std::int64_t(count)}));
}

linear::Weight bf16_linear(Placer& at, int slot, const std::string& name, int rows, int cols) {
  linear::Weight w{.rows = rows, .cols = cols};
  w.codes = at(slot, name + ".weight", std::size_t(rows) * cols * sizeof(__nv_bfloat16), Dtype::bf16, {rows, cols});
  w.bias = bf16s(at, slot, name + ".bias", std::size_t(rows));
  return w;
}

template <class LayerT>
void walk_lm_norms(Placer& at, int slot, const std::string& p, const Config& cfg, LayerT& l) {
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", std::size_t(cfg.hidden));
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", std::size_t(cfg.hidden));
  if (cfg.has_qk_norm) {
    l.q_norm = bf16s(at, slot, p + "self_attn.q_norm.weight", std::size_t(cfg.head_dim));
    l.k_norm = bf16s(at, slot, p + "self_attn.k_norm.weight", std::size_t(cfg.head_dim));
  }
}

template <class LayerT>
void walk_layer_tail(Placer& at, int slot, const std::string& p, const Config& cfg, LayerT& l) {
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto scales = [&](const std::string& name, int rows, bool cont) {
    const std::size_t bytes = std::size_t(rows) * sizeof(float);
    return reinterpret_cast<float*>(cont ? at.append(slot, name + ".weight_scale", bytes, Dtype::f32, {rows, 1})
                                         : at(slot, name + ".weight_scale", bytes, Dtype::f32, {rows, 1}));
  };
  l.qkv.scale = scales(a + "q_proj", q, false);
  scales(a + "k_proj", kv, true);
  scales(a + "v_proj", kv, true);
  l.gate_up.scale = scales(m + "gate_proj", cfg.ffn, false);
  scales(m + "up_proj", cfg.ffn, true);
  l.o.scale = scales(a + "o_proj", cfg.hidden, false);
  l.down.scale = scales(m + "down_proj", cfg.hidden, false);
  walk_lm_norms(at, slot, p, cfg, l);
}

template <Dtype W>
Layer walk_dense_layer(Placer& at, int slot, const std::string& p, const Config& cfg) {
  constexpr std::size_t k_elem = (W == Dtype::bf16) ? sizeof(__nv_bfloat16) : 1;
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto mat = [&](const std::string& name, int rows, int cols, bool cont) {
    const std::size_t bytes = std::size_t(rows) * cols * k_elem;
    return cont ? at.append(slot, name + ".weight", bytes, W, {rows, cols})
                : at(slot, name + ".weight", bytes, W, {rows, cols});
  };
  Layer l;
  l.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  l.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  l.o = {.rows = cfg.hidden, .cols = q};
  l.down = {.rows = cfg.hidden, .cols = cfg.ffn};
  l.qkv.codes = mat(a + "q_proj", q, cfg.hidden, false);
  mat(a + "k_proj", kv, cfg.hidden, true);
  mat(a + "v_proj", kv, cfg.hidden, true);
  l.gate_up.codes = mat(m + "gate_proj", cfg.ffn, cfg.hidden, false);
  mat(m + "up_proj", cfg.ffn, cfg.hidden, true);
  l.o.codes = mat(a + "o_proj", cfg.hidden, q, false);
  l.down.codes = mat(m + "down_proj", cfg.hidden, cfg.ffn, false);
  if constexpr (W == Dtype::i8) walk_layer_tail(at, slot, p, cfg, l);
  else walk_lm_norms(at, slot, p, cfg, l);
  if (cfg.has_qkv_bias) {
    l.qkv.bias = bf16s(at, slot, a + "q_proj.bias", std::size_t(q));
    bf16s_append(at, slot, a + "k_proj.bias", std::size_t(kv));
    bf16s_append(at, slot, a + "v_proj.bias", std::size_t(kv));
  }
  return l;
}

LayerW4 walk_layer_w4(Placer& at, int slot, const std::string& p, const Config& cfg,
                      std::vector<W4Job>* w4_jobs = nullptr) {
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  struct Proj {
    const char* suffix;
    int rows, cols;
    bool cont;
  };
  const std::array<Proj, 7> projs = {{
      {"self_attn.q_proj", q, cfg.hidden, false},
      {"self_attn.k_proj", kv, cfg.hidden, true},
      {"self_attn.v_proj", kv, cfg.hidden, true},
      {"mlp.gate_proj", cfg.ffn, cfg.hidden, false},
      {"mlp.up_proj", cfg.ffn, cfg.hidden, true},
      {"self_attn.o_proj", cfg.hidden, q, false},
      {"mlp.down_proj", cfg.hidden, cfg.ffn, false},
  }};

  LayerW4 l;
  l.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  l.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  l.o = {.rows = cfg.hidden, .cols = q};
  l.down = {.rows = cfg.hidden, .cols = cfg.ffn};

  std::uint8_t* codes[7];
  std::uint16_t* params[7];
  for (int i = 0; i < 7; ++i) {
    const std::size_t bytes = std::size_t(projs[i].rows) * projs[i].cols / 2;
    codes[i] = reinterpret_cast<std::uint8_t*>(projs[i].cont ? at.reserve_cont(slot, bytes) : at.reserve(slot, bytes));
  }
  for (int i = 0; i < 7; ++i) {
    const std::size_t bytes = std::size_t(projs[i].rows) * (projs[i].cols / k_w4_group) * sizeof(std::uint16_t);
    params[i] = reinterpret_cast<std::uint16_t*>(projs[i].cont ? at.reserve_cont(slot, bytes) : at.reserve(slot, bytes));
  }

  l.qkv.codes = codes[0], l.gate_up.codes = codes[3], l.o.codes = codes[5], l.down.codes = codes[6];
  l.qkv.params = params[0], l.gate_up.params = params[3], l.o.params = params[5], l.down.params = params[6];

  if (w4_jobs && at.checkpoint() && codes[0]) {
    for (int i = 0; i < 7; ++i) {
      const auto& pr = projs[i];
      const TensorView& tv = expect_tensor(*at.checkpoint(), p + pr.suffix + ".weight", Dtype::i8, {pr.rows, pr.cols});
      w4_jobs->push_back({reinterpret_cast<const std::int8_t*>(tv.data), codes[i], params[i], pr.rows, pr.cols});
    }
  }

  walk_layer_tail(at, slot, p, cfg, l);
  return l;
}

LayerW4A8 walk_layer_w4a8(Placer& at, int slot, const std::string& p, const Config& cfg, int group_size, int rank,
                          bool has_smooth, std::vector<W4A8PrepJob>* prep_jobs = nullptr) {
  auto walk_proj = [&](const FusedProjSpec& sp) -> linear::Weight {
    const std::string base = p + sp.suffix;
    const int groups = sp.cols / group_size;
    linear::Weight w{};
    w.rows = sp.rows;
    w.cols = sp.cols;
    w.rank = rank;
    w.group_size = group_size;
    w.codes = at(slot, base + ".q_weight", std::size_t(sp.rows) * (sp.cols / 2), Dtype::u8, {sp.rows, sp.cols / 2});
    const std::size_t ws_bytes = std::size_t(sp.rows) * groups * sizeof(__half);
    __half* ws_dst = nullptr;
    if (prep_jobs && at.checkpoint()) {
      ws_dst = reinterpret_cast<__half*>(at.reserve(slot, ws_bytes));
      w.w_scale = ws_dst;
    } else {
      w.w_scale = reinterpret_cast<const __half*>(at(slot, base + ".w_scale", ws_bytes, Dtype::f16, {sp.rows, groups}));
    }
    if (rank > 0) {
      w.lora_up = reinterpret_cast<const __nv_bfloat16*>(
          at(slot, base + ".lora_up", std::size_t(sp.rows) * rank * sizeof(__nv_bfloat16), Dtype::bf16, {sp.rows, rank}));
    }
    __nv_bfloat16* ld_dst = nullptr;
    if (rank > 0) {
      const std::size_t ld_bytes = std::size_t(rank) * sp.cols * sizeof(__nv_bfloat16);
      if (prep_jobs && at.checkpoint() && has_smooth) {
        ld_dst = reinterpret_cast<__nv_bfloat16*>(at.reserve(slot, ld_bytes));
        w.lora_down = ld_dst;
      } else {
        w.lora_down = reinterpret_cast<const __nv_bfloat16*>(
            at(slot, base + ".lora_down", ld_bytes, Dtype::bf16, {rank, sp.cols}));
      }
    }
    if (has_smooth) {
      w.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(
          at(slot, base + ".smooth_scale", std::size_t(sp.cols) * sizeof(__nv_bfloat16), Dtype::bf16, {sp.cols}));
    }
    if (prep_jobs && at.checkpoint() && ws_dst) {
      const TensorView& ws_v = expect_tensor(*at.checkpoint(), base + ".w_scale", Dtype::f16, {sp.rows, groups});
      W4A8PrepJob job{
          .src_scale = reinterpret_cast<const __half*>(ws_v.data),
          .dst_scale = ws_dst,
          .rows = sp.rows,
          .cols = sp.cols,
          .groups = groups,
          .rank = rank,
      };
      if (rank > 0 && has_smooth && ld_dst) {
        const TensorView& ld_v = expect_tensor(*at.checkpoint(), base + ".lora_down", Dtype::bf16, {rank, sp.cols});
        const TensorView& sm_v = expect_tensor(*at.checkpoint(), base + ".smooth_scale", Dtype::bf16, {sp.cols});
        job.src_lora_down = reinterpret_cast<const __nv_bfloat16*>(ld_v.data);
        job.src_smooth = reinterpret_cast<const __nv_bfloat16*>(sm_v.data);
        job.dst_lora_down = ld_dst;
      }
      prep_jobs->push_back(job);
    }
    return w;
  };

  const auto projs = fused_projs(cfg);
  LayerW4A8 l{};
  l.qkv = walk_proj(projs[0]);
  l.o = walk_proj(projs[1]);
  l.gate_up = walk_proj(projs[2]);
  l.down = walk_proj(projs[3]);
  walk_lm_norms(at, slot, p, cfg, l);
  return l;
}

LayerNvfp4 walk_layer_nvfp4(Placer& at, int slot, const std::string& p, const Config& cfg, int hadamard,
                            bool scales_packed, bool has_pre_scale = false,
                            std::vector<Nvfp4ScaleJob>* scale_jobs = nullptr) {
  LayerNvfp4 l;
  l.scales_packed = scales_packed;
  const auto projs = fused_projs(cfg);
  linear::Weight* dsts[4] = {&l.qkv, &l.o, &l.gate_up, &l.down};
  for (int i = 0; i < 4; ++i) {
    const FusedProjSpec& pr = projs[i];
    const std::string base = p + pr.suffix;
    const std::size_t code_bytes = std::size_t(pr.rows) * (pr.cols / 2);
    const std::size_t scale_bytes = std::size_t(pr.rows) * (pr.cols / linear::nvfp4::k_block_elems);
    linear::Weight& w = *dsts[i];
    w = {.rows = pr.rows, .cols = pr.cols, .group_size = linear::nvfp4::k_block_elems, .hadamard = hadamard};
    w.codes = at(slot, base + ".weight", code_bytes, Dtype::u8, {pr.rows, pr.cols / 2});
    if (scale_jobs) {
      auto* dst = reinterpret_cast<std::uint8_t*>(at.reserve(slot, scale_bytes));
      if (at.checkpoint() && dst) {
        const TensorView& tv = expect_tensor(*at.checkpoint(), base + ".weight_scale", Dtype::f8_e4m3,
                                             {pr.rows, pr.cols / linear::nvfp4::k_block_elems});
        scale_jobs->push_back({tv.data, dst, pr.rows, pr.cols});
      }
      w.block_scale = dst;
    } else {
      w.block_scale = reinterpret_cast<const std::uint8_t*>(
          at(slot, base + ".weight_scale", scale_bytes, Dtype::f8_e4m3,
             {pr.rows, pr.cols / linear::nvfp4::k_block_elems}));
    }
    w.scale = reinterpret_cast<float*>(at(slot, base + ".weight_scale_2", sizeof(float), Dtype::f32, {1}));
  }
  walk_lm_norms(at, slot, p, cfg, l);
  if (has_pre_scale) {
    l.o.smooth_scale =
        reinterpret_cast<const __nv_bfloat16*>(at.reserve(slot, std::size_t(cfg.q_dim()) * sizeof(__nv_bfloat16)));
    l.down.smooth_scale =
        reinterpret_cast<const __nv_bfloat16*>(at.reserve(slot, std::size_t(cfg.ffn) * sizeof(__nv_bfloat16)));
  }
  return l;
}

void pack_nvfp4_scales_cpu(const Nvfp4ScaleJob& job) {
  const int k64 = job.cols / linear::nvfp4::k_mma_k;
  constexpr int k_tile = 32;
  for (int r0 = 0; r0 < job.rows; r0 += k_tile) {
    const int r1 = std::min(r0 + k_tile, job.rows);
    for (int k0 = 0; k0 < k64; k0 += k_tile) {
      const int k1 = std::min(k0 + k_tile, k64);
      for (int r = r0; r < r1; ++r) {
        const std::byte* srow = job.src_linear + std::size_t(r) * k64 * sizeof(std::uint32_t);
        for (int k = k0; k < k1; ++k) {
          std::uint32_t word = 0;
          std::memcpy(&word, srow + std::size_t(k) * sizeof(std::uint32_t), sizeof(word));
          std::memcpy(job.dst_packed + (std::size_t(k) * job.rows + r) * sizeof(std::uint32_t), &word, sizeof(word));
        }
      }
    }
  }
}

struct W4A8ShapeInfo {
  int group_size = linear::int4::default_group_size;
  int rank = 0;
  bool has_smooth = false;
};

W4A8ShapeInfo inspect_w4a8_shapes(const Safetensors& ckpt, const Config& cfg) {
  const std::string base = std::string(cfg.lm_root()) + "layers.0.self_attn.qkv_proj";
  const TensorView& ws = ckpt.at(base + ".w_scale");
  if (ws.dtype != Dtype::f16 || ws.shape.size() != 2 || ws.shape[0] != cfg.qkv_rows() || ws.shape[1] <= 0 ||
      (cfg.hidden % ws.shape[1]) != 0)
    throw std::runtime_error("text_w4a8: invalid w_scale shape on " + base);
  const int grp = static_cast<int>(cfg.hidden / ws.shape[1]);
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error("text_w4a8: unsupported group_size " + std::to_string(grp));
  int rank = 0;
  if (ckpt.has(base + ".lora_up")) {
    const TensorView& lu = ckpt.at(base + ".lora_up");
    if (lu.dtype != Dtype::bf16 || lu.shape.size() != 2 || lu.shape[0] != cfg.qkv_rows() || lu.shape[1] <= 0 ||
        lu.shape[1] > linear::int4::max_rank || (lu.shape[1] % 8) != 0)
      throw std::runtime_error("text_w4a8: invalid lora_up shape on " + base);
    rank = static_cast<int>(lu.shape[1]);
  }
  const bool has_smooth = ckpt.has(base + ".smooth_scale");
  return {grp, rank, has_smooth};
}

Merger walk_merger(Placer& at, int slot, const std::string& p, const Config& cfg, int norm_width) {
  const int mcols = cfg.merged_cols();
  return {bf16_linear(at, slot, p + "linear_fc1", mcols, mcols),
          bf16_linear(at, slot, p + "linear_fc2", cfg.hidden, mcols),
          bf16s(at, slot, p + "norm.weight", std::size_t(norm_width)),
          bf16s(at, slot, p + "norm.bias", std::size_t(norm_width))};
}

Vision walk_vision(Placer& at, const Config& cfg, int v_pieces) {
  Vision v;
  if (v_pieces <= 0 || !cfg.has_vision()) return v;
  const std::string vis(cfg.visual_root());
  const std::vector<VisionStage> sched = vision_schedule(cfg, v_pieces);
  const int vh = cfg.vision_hidden;
  const int pcols = cfg.patch_cols();
  const int mcols = cfg.merged_cols();

  v.patch = {.rows = vh, .cols = pcols};
  v.patch.codes = at(0, vis + "patch_embed.proj.weight", std::size_t(vh) * pcols * sizeof(__nv_bfloat16), Dtype::bf16,
                     {vh, 3, cfg.temporal_patch, cfg.patch_size, cfg.patch_size});
  v.patch.bias = bf16s(at, 0, vis + "patch_embed.proj.bias", std::size_t(vh));
  v.pos = reinterpret_cast<const __nv_bfloat16*>(
      at(0, vis + "pos_embed.weight", std::size_t(cfg.pos_grid) * cfg.pos_grid * vh * sizeof(__nv_bfloat16),
         Dtype::bf16, {std::int64_t(cfg.pos_grid) * cfg.pos_grid, vh}));

  v.blocks.resize(std::size_t(cfg.vision_blocks));
  auto place_block = [&](int slot, int b) {
    const std::string p = vis + "blocks." + std::to_string(b) + ".";
    VisionBlock& block = v.blocks[std::size_t(b)];
    block.qkv = bf16_linear(at, slot, p + "attn.qkv", 3 * vh, vh);
    block.proj = bf16_linear(at, slot, p + "attn.proj", vh, vh);
    block.fc1 = bf16_linear(at, slot, p + "mlp.linear_fc1", cfg.vision_ffn, vh);
    block.fc2 = bf16_linear(at, slot, p + "mlp.linear_fc2", vh, cfg.vision_ffn);
    block.norm1_w = bf16s(at, slot, p + "norm1.weight", std::size_t(vh));
    block.norm1_b = bf16s(at, slot, p + "norm1.bias", std::size_t(vh));
    block.norm2_w = bf16s(at, slot, p + "norm2.weight", std::size_t(vh));
    block.norm2_b = bf16s(at, slot, p + "norm2.bias", std::size_t(vh));
  };

  for (int piece = 0; piece < int(sched.size()); ++piece) {
    const VisionStage& st = sched[std::size_t(piece)];
    for (int b = st.pre_begin; b < st.pre_end; ++b) place_block(piece, b);
    if (st.ds_tap >= 0 && st.ds_tap < cfg.deepstack_count) {
      v.deepstack[std::size_t(st.ds_tap)] =
          walk_merger(at, piece, vis + "deepstack_merger_list." + std::to_string(st.ds_tap) + ".", cfg, mcols);
    }
    for (int b = st.post_begin; b < st.post_end; ++b) place_block(piece, b);
    if (st.emit_final) v.merger = walk_merger(at, piece, vis + "merger.", cfg, vh);
  }
  return v;
}

void pack_w4_rows(const W4Job& job, int row_begin, int row_end) {
  const int groups_per_row = job.cols / k_w4_group;
  constexpr float k_ratios[2] = {1.0f, 0.92f};
  for (int r = row_begin; r < row_end; ++r) {
    const std::int8_t* src_row = job.src + std::size_t(r) * job.cols;
    std::uint8_t* dst_codes = job.codes + std::size_t(r) * (job.cols / 2);
    std::uint16_t* dst_params = job.params + std::size_t(r) * groups_per_row;
    for (int g = 0; g < groups_per_row; ++g) {
      const std::int8_t* v = src_row + g * k_w4_group;
      int vmin = v[0], vmax = v[0];
      for (int i = 1; i < k_w4_group; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
      }
      int best_lo = vmin, best_span = vmax - vmin;
      if (best_span > 15) {
        const float mid = 0.5f * float(vmin + vmax), half = 0.5f * float(vmax - vmin);
        std::int64_t best_err = (1LL << 60);
        for (float ratio : k_ratios) {
          const int lo = std::clamp(int(std::lrintf(mid - half * ratio)), -127, 127);
          const int hi = std::clamp(int(std::lrintf(mid + half * ratio)), lo, 127);
          const int span = hi - lo;
          if (span <= 0) continue;
          const float inv_step = 15.0f / float(span), step = float(span) * (1.0f / 15.0f);
          std::int64_t err = 0;
          for (int i = 0; i < k_w4_group; ++i) {
            const int q = std::clamp(int(std::lrintf(float(v[i] - lo) * inv_step)), 0, 15);
            const int hat = std::clamp(int(std::lrintf(float(lo) + float(q) * step)), -127, 127);
            const int d = int(v[i]) - hat;
            err += std::int64_t(d) * d;
          }
          if (err < best_err) best_err = err, best_lo = lo, best_span = span;
        }
      }
      dst_params[g] = static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(best_lo))) |
                      static_cast<std::uint16_t>(static_cast<std::uint16_t>(best_span) << 8);
      std::uint8_t* out = dst_codes + g * (k_w4_group / 2);
      if (best_span == 0) {
        std::memset(out, 0, k_w4_group / 2);
      } else {
        const float inv_step = 15.0f / float(best_span);
        for (int i = 0; i < k_w4_group; i += 2) {
          const int q0 = std::clamp(int(std::lrintf(float(v[i] - best_lo) * inv_step)), 0, 15);
          const int q1 = std::clamp(int(std::lrintf(float(v[i + 1] - best_lo) * inv_step)), 0, 15);
          out[i >> 1] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
      }
    }
  }
}

struct PackedCacheHeader {
  char magic[8];
  std::uint64_t version, total_bytes, ckpt_bytes, ckpt_mtime, pad[507];
};
static_assert(sizeof(PackedCacheHeader) == 4096);

struct PackedCacheSpec {
  fs::path path;
  std::array<char, 8> magic{};
  std::uint64_t version = 0;
  std::uint64_t ckpt_bytes = 0;
  std::uint64_t ckpt_mtime = 0;
  const char* tag = "";
};

bool read_ckpt_stamp(const fs::path& ckpt_path, std::uint64_t& bytes, std::uint64_t& mtime) {
  bytes = mtime = 0;
  std::error_code ec;
  if (ckpt_path.empty() || !fs::is_regular_file(ckpt_path, ec)) return false;
  bytes = fs::file_size(ckpt_path, ec);
  if (ec) return false;
  const auto mt = fs::last_write_time(ckpt_path, ec);
  if (ec) return false;
  mtime = static_cast<std::uint64_t>(mt.time_since_epoch().count());
  return true;
}

PackedCacheSpec w4_cache_spec(const fs::path& ckpt_path, bool load_vision) {
  PackedCacheSpec spec{{}, k_w4_magic, k_w4_version, 0, 0, "text_w4"};
  if (!read_ckpt_stamp(ckpt_path, spec.ckpt_bytes, spec.ckpt_mtime)) return spec;
  const fs::path root = parse::default_cache_dir();
  if (!root.empty()) {
    spec.path = root / "text-w4a16" /
                (ckpt_path.stem().string() + "_w4g32_v5_" + std::to_string(spec.ckpt_bytes) +
                 (load_vision ? "" : "_txt") + ".bin");
  }
  return spec;
}

PackedCacheSpec comfy_nvfp4_cache_spec(const fs::path& ckpt_path, bool load_vision, bool has_pre_scale) {
  PackedCacheSpec spec{{}, k_comfy_nvfp4_magic, k_comfy_nvfp4_version, 0, 0, "text_nvfp4_comfy"};
  if (!read_ckpt_stamp(ckpt_path, spec.ckpt_bytes, spec.ckpt_mtime)) return spec;
  const fs::path root = parse::default_cache_dir();
  if (!root.empty()) {
    spec.path = root / "text-nvfp4-comfy" /
                (ckpt_path.stem().string() + "_nvfp4_v1_" + std::to_string(spec.ckpt_bytes) + "_" +
                 std::to_string(spec.ckpt_mtime) + (load_vision ? "_vis" : "_txt") +
                 (has_pre_scale ? "_pre" : "_nopre") + ".bin");
  }
  return spec;
}

struct PackedLayerCache {
  static bool header_matches(const os::MappedFile& mapped, const PackedCacheSpec& spec, std::size_t total) noexcept {
    if (mapped.size() != sizeof(PackedCacheHeader) + total) return false;
    PackedCacheHeader hdr{};
    std::memcpy(&hdr, mapped.data(), sizeof(hdr));
    return std::memcmp(hdr.magic, spec.magic.data(), 8) == 0 && hdr.version == spec.version &&
           hdr.total_bytes == total && hdr.ckpt_bytes == spec.ckpt_bytes && hdr.ckpt_mtime == spec.ckpt_mtime;
  }

  static std::shared_ptr<const os::MappedFile> open_mapped(const PackedCacheSpec& spec, std::size_t total) {
    std::error_code ec;
    if (spec.path.empty() || !fs::is_regular_file(spec.path, ec)) return nullptr;
    std::shared_ptr<os::MappedFile> mapped;
    try {
      mapped = std::make_shared<os::MappedFile>(spec.path);
    } catch (...) {
      return nullptr;
    }
    if (!header_matches(*mapped, spec, total)) return nullptr;
    detail::release_mapped_pages(*mapped);
    return mapped;
  }

  static bool load_ram(const PackedCacheSpec& spec, std::byte* dst, std::size_t total) {
    std::error_code ec;
    if (spec.path.empty() || !fs::is_regular_file(spec.path, ec)) return false;
    os::MappedFile mapped;
    try {
      mapped = os::MappedFile(spec.path);
    } catch (...) {
      return false;
    }
    if (!header_matches(mapped, spec, total)) return false;
    const ByteSource src{mapped.data() + sizeof(PackedCacheHeader), total, &mapped, sizeof(PackedCacheHeader)};
    const bool was_warm = detail::source_uses_mmap(src);
    PinnedUploader loader(spec.tag);
    loader.read_host(dst, src);
    if (was_warm) detail::release_mapped_pages(mapped);
    return true;
  }

  class Writer {
   public:
    Writer() noexcept = default;
    ~Writer() noexcept { abort(); }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    Writer(Writer&& o) noexcept
        : fp_(std::exchange(o.fp_, nullptr)), tmp_(std::move(o.tmp_)), dst_(std::move(o.dst_)),
          written_(std::exchange(o.written_, 0)), expected_(std::exchange(o.expected_, 0)) {}
    Writer& operator=(Writer&& o) noexcept {
      if (this != &o) {
        abort();
        fp_ = std::exchange(o.fp_, nullptr), tmp_ = std::move(o.tmp_), dst_ = std::move(o.dst_);
        written_ = std::exchange(o.written_, 0), expected_ = std::exchange(o.expected_, 0);
      }
      return *this;
    }

    static std::optional<Writer> open(const PackedCacheSpec& spec, std::size_t total) {
      if (spec.path.empty()) return std::nullopt;
      std::error_code ec;
      const fs::path dir = spec.path.parent_path();
      fs::create_directories(dir, ec);
      if (ec || !fs::is_directory(dir, ec)) return std::nullopt;
      quant::sweep_stale_temps(dir, spec.tag);
      const auto sp = fs::space(dir, ec);
      if (ec || sp.available < k_cache_free_headroom_bytes || sp.available - k_cache_free_headroom_bytes < total)
        return std::nullopt;
      fs::path tmp = spec.path;
      tmp += ".tmp." + std::to_string(os::process_id());
      std::FILE* fp = os::open_file_write(tmp);
      if (!fp) return std::nullopt;
      Writer w;
      w.fp_ = fp, w.tmp_ = std::move(tmp), w.dst_ = spec.path, w.expected_ = total;
      PackedCacheHeader hdr{};
      std::memcpy(hdr.magic, spec.magic.data(), 8);
      hdr.version = spec.version, hdr.total_bytes = total;
      hdr.ckpt_bytes = spec.ckpt_bytes, hdr.ckpt_mtime = spec.ckpt_mtime;
      if (!w.write_raw(&hdr, sizeof(hdr))) {
        w.abort();
        return std::nullopt;
      }
      return w;
    }

    bool write_bytes(const void* buf, std::size_t len) {
      if (!fp_ || !write_raw(buf, len)) return false;
      written_ += len;
      return true;
    }

    bool write_piece(const void* buf, std::size_t raw_bytes) {
      if (!write_bytes(buf, raw_bytes)) return false;
      const std::size_t pad = round_up(raw_bytes, k_align) - raw_bytes;
      if (pad == 0) return true;
      alignas(k_align) static constexpr std::byte k_zeros[k_align]{};
      return write_bytes(k_zeros, pad);
    }

    bool finish() {
      if (!fp_ || written_ != expected_) {
        abort();
        return false;
      }
      bool ok = false;
      try {
        ok = (std::fflush(fp_) == 0);
        if (ok) os::sync_file(fp_, tmp_);
        ok = (std::fclose(fp_) == 0) && ok;
        fp_ = nullptr;
        if (ok) os::atomic_replace(tmp_, dst_, true);
      } catch (...) {
        ok = false;
      }
      if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
      }
      if (!ok) {
        std::error_code ec;
        fs::remove(tmp_, ec);
      }
      tmp_.clear();
      return ok;
    }

    void abort() noexcept {
      if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
      }
      if (!tmp_.empty()) {
        std::error_code ec;
        fs::remove(tmp_, ec);
        tmp_.clear();
      }
    }

   private:
    bool write_raw(const void* buf, std::size_t len) {
      const auto* ptr = static_cast<const std::byte*>(buf);
      while (len > 0) {
        const std::size_t chunk = std::min<std::size_t>(len, std::size_t(64) << 20);
        if (std::fwrite(ptr, 1, chunk, fp_) != chunk) return false;
        ptr += chunk, len -= chunk;
      }
      return true;
    }

    std::FILE* fp_ = nullptr;
    fs::path tmp_, dst_;
    std::size_t written_ = 0, expected_ = 0;
  };

  static void save_ram(const PackedCacheSpec& spec, const std::byte* src, std::size_t total) {
    if (auto w = Writer::open(spec, total)) {
      if (w->write_bytes(src, total)) (void)w->finish();
    }
  }
};

void load_final_norm(const Safetensors& ckpt, const Config& cfg, Host& host) {
  if (!cfg.has_final_norm) return;
  const std::string key = std::string(cfg.lm_root()) + "norm.weight";
  if (!ckpt.has(key)) return;
  host.final_norm.resize(std::size_t(cfg.hidden));
  read_into(ckpt, key, host.final_norm.data(), std::size_t(cfg.hidden));
}

bool is_32b_vision_layout(const Config& cfg) noexcept {
  return cfg.vision_blocks == 27 && cfg.deepstack_count == 3 && cfg.deepstack_blocks[0] == 8 &&
         cfg.deepstack_blocks[1] == 16 && cfg.deepstack_blocks[2] == 24;
}

int pick_vision_pieces(const Config& cfg, bool load_vision, bool prefer_w4) noexcept {
  if (!load_vision || !cfg.has_vision()) return 0;
  return (prefer_w4 && is_32b_vision_layout(cfg)) ? k_vision_pieces_w4 : vision_pieces;
}

struct PieceLayout {
  std::vector<std::size_t> starts;
  std::vector<std::size_t> ends;
  std::size_t total = 0;
  std::size_t slot = 0;
};

template <class WalkLayer>
PieceLayout measure_pieces(const Config& cfg, int v_pieces, WalkLayer&& walk_layer) {
  const int total_pieces = v_pieces + cfg.layers;
  Placer sizing(std::vector<std::byte*>(static_cast<std::size_t>(total_pieces), nullptr));
  if (v_pieces > 0) walk_vision(sizing, cfg, v_pieces);
  for (int layer = 0; layer < cfg.layers; ++layer) walk_layer(sizing, v_pieces + layer);
  PieceLayout out;
  out.starts.resize(static_cast<std::size_t>(total_pieces));
  out.ends.resize(static_cast<std::size_t>(total_pieces));
  for (int p = 0; p < total_pieces; ++p) {
    out.starts[std::size_t(p)] = out.total;
    out.ends[std::size_t(p)] = sizing.end(p);
    out.total += round_up(sizing.end(p), k_align);
    out.slot = std::max(out.slot, sizing.end(p));
  }
  return out;
}

void try_pin_table(LayerTable& store, bool allow_pin) {
  if (store.spilled() || !allow_pin) return;
  if (should_pin_host(store.total_bytes())) {
    if (!store.pin(0, "text_weights_unpinned")) {
      log("[tela:perf]", "event=text_weights_pin_fallback reason=pinned_alloc_failed impact=pageable_bounce");
    }
  } else {
    perf::state().note("text_weights_unpinned", "host_ram_budget_pageable");
    log("[tela:perf]", "event=text_weights_pin_fallback reason=host_ram_budget impact=pageable_bounce");
  }
  if (!store.is_pinned()) {
    log("text_weights", std::format("host=pageable gb={:.2f} slot_mb={:.1f} (using pinned bounce staging)",
                                    double(store.total_bytes()) / 1e9, double(store.slot_bytes()) / 1048576.0));
  }
}

struct AllocatedHost {
  Host host;
  std::vector<std::byte*> bases;
  std::size_t total = 0;
};

template <class WalkLayer>
AllocatedHost allocate_host(const Config& cfg, WeightPrecision precision, int v_pieces, WalkLayer&& walk_layer_fn,
                            bool allow_pin = true) {
  const PieceLayout lay = measure_pieces(cfg, v_pieces, walk_layer_fn);
  AllocatedHost out;
  out.host.precision = precision;
  out.host.vision_piece_count = v_pieces;
  out.host.pieces.slot_bytes = lay.slot;
  out.total = lay.total;

  if (!allow_pin) return out;
  const std::size_t pin_headroom = os::host_pin_headroom_bytes();
  if (should_pin_host(out.total)) {
    try {
      out.host.region = try_pin(out.total, pin_headroom);
      if (out.host.region && !out.host.region->is_pinned()) out.host.region.reset();
    } catch (const std::exception& ex) {
      perf::state().note("text_weights_unpinned", "pinned_alloc_failed_mmap");
      log("[tela:perf]",
          std::format("event=text_weights_pin_fallback reason=pinned_alloc_failed impact=mmap_stream err={}",
                      ex.what()));
    }
  } else {
    perf::state().note("text_weights_unpinned", "host_ram_budget_mmap");
    log("[tela:perf]", "event=text_weights_pin_fallback reason=host_ram_budget impact=mmap_stream");
  }

  std::byte* const base = out.host.data();
  if (!base) return out;
  out.bases.resize(lay.starts.size());
  out.host.pieces.copies.resize(lay.starts.size());
  for (std::size_t p = 0; p < lay.starts.size(); ++p) {
    out.bases[p] = base + lay.starts[p];
    out.host.pieces.copies[p] = {{out.bases[p], 0, lay.ends[p]}};
  }
  return out;
}

std::vector<HostCopy> to_host_copies(const Safetensors& ckpt, const std::vector<Job>& jobs) {
  std::vector<HostCopy> out;
  out.reserve(jobs.size());
  for (const Job& job : jobs) out.push_back({job.to, ckpt.slice(job.from, job.bytes)});
  return out;
}

void write_embed_i8(const Safetensors& src, const Config& cfg, const detail::EmbedMeta& embed_meta,
                    SafetensorsStreamWriter& writer, bool release_pages) {
  const TensorView& ev = src.at(std::string(cfg.lm_root()) + "embed_tokens.weight");
  if (embed_meta.dtype == Dtype::i8) {
    writer.write_host(ev.data, ev.bytes);
    writer.write_host(embed_meta.scales.data(), embed_meta.scales.size() * sizeof(float));
  } else {
    constexpr std::size_t k_embed_chunk = 4096;
    const auto* src_bf16 = reinterpret_cast<const __nv_bfloat16*>(ev.data);
    std::vector<float> scales(embed_meta.vocab_rows);
    std::vector<std::int8_t> chunk(std::min(k_embed_chunk, embed_meta.vocab_rows) * std::size_t(cfg.hidden));
    for (std::size_t row0 = 0; row0 < embed_meta.vocab_rows; row0 += k_embed_chunk) {
      const std::size_t count = std::min(k_embed_chunk, embed_meta.vocab_rows - row0);
      run_parallel(k_pack_threads, count, [&](std::size_t i) {
        scales[row0 + i] = detail::quant_embed_int8(src_bf16 + (row0 + i) * std::size_t(cfg.hidden),
                                                    chunk.data() + i * std::size_t(cfg.hidden), cfg.hidden);
      });
      writer.write_host(chunk.data(), count * std::size_t(cfg.hidden));
    }
    writer.write_host(scales.data(), scales.size() * sizeof(float));
  }
  if (release_pages) {
    src.advise_dontneed(ev.data, ev.bytes);
    os::trim_working_set(std::size_t(256) << 20);
  }
}

void dequant_src_proj(const Safetensors& src, const std::string& name, int rows, int cols, std::uint8_t* d_stage,
                      float* d_scale, float* dst_f32, cudaStream_t stream, bool release_pages) {
  const TensorView& wv = src.at(name + ".weight");
  if (wv.shape.size() != 2 || wv.shape[0] != rows || wv.shape[1] != cols)
    throw std::runtime_error(src.path().string() + ": unexpected shape for " + name + ".weight");
  if (wv.dtype == Dtype::i8) {
    const TensorView& sv = expect_tensor(src, name + ".weight_scale", Dtype::f32, {rows, 1});
    CUDA_CHECK(cudaMemcpyAsync(d_stage, wv.data, wv.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_scale, sv.data, sv.bytes, cudaMemcpyHostToDevice, stream));
    linear::int8::dequantize_weight({.codes = d_stage, .scale = d_scale, .rows = rows, .cols = cols}, dst_f32, stream);
    if (release_pages) {
      src.advise_dontneed(wv.data, wv.bytes);
      src.advise_dontneed(sv.data, sv.bytes);
      os::trim_working_set(std::size_t(256) << 20);
    }
  } else if (wv.dtype == Dtype::bf16) {
    CUDA_CHECK(cudaMemcpyAsync(d_stage, wv.data, wv.bytes, cudaMemcpyHostToDevice, stream));
    vision_ops::widen_bf16(reinterpret_cast<const __nv_bfloat16*>(d_stage), dst_f32, std::size_t(rows) * cols, stream);
    if (release_pages) {
      src.advise_dontneed(wv.data, wv.bytes);
      os::trim_working_set(std::size_t(256) << 20);
    }
  } else {
    throw std::runtime_error(src.path().string() + ": unsupported dtype " + std::string(dtype_name(wv.dtype)) +
                             " for " + name + ".weight (expected I8 or BF16)");
  }
}

void dequant_fused_proj(const Safetensors& src, const Config& cfg, const std::string& p, int pi, std::uint8_t* d_stage,
                        float* d_scale, float* dst_f32, cudaStream_t stream, bool release_pages) {
  auto part = [&](const char* suf, int rows, int cols, int row_off) {
    dequant_src_proj(src, p + suf, rows, cols, d_stage, d_scale, dst_f32 + std::size_t(row_off) * cols, stream,
                     release_pages);
  };
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  if (pi == 0) {
    part("self_attn.q_proj", q, cfg.hidden, 0);
    part("self_attn.k_proj", kv, cfg.hidden, q);
    part("self_attn.v_proj", kv, cfg.hidden, q + kv);
  } else if (pi == 1) {
    part("self_attn.o_proj", cfg.hidden, q, 0);
  } else if (pi == 2) {
    part("mlp.gate_proj", cfg.ffn, cfg.hidden, 0);
    part("mlp.up_proj", cfg.ffn, cfg.hidden, cfg.ffn);
  } else {
    part("mlp.down_proj", cfg.hidden, cfg.ffn, 0);
  }
}

std::vector<std::string> collect_visual_names(const Safetensors& src, const std::string& vis) {
  std::vector<std::string> out;
  for (const std::string& name : src.names())
    if (name.starts_with(vis)) out.push_back(name);
  std::sort(out.begin(), out.end());
  return out;
}

void push_view_spec(std::vector<TensorSpec>& specs, const Safetensors& src, const std::string& name) {
  const TensorView& v = src.at(name);
  specs.push_back({name, dtype_name(v.dtype), v.shape, v.bytes});
}

void write_host_view(SafetensorsStreamWriter& writer, const Safetensors& src, const std::string& name,
                     bool release_pages = false) {
  const TensorView& v = src.at(name);
  writer.write_host(v.data, v.bytes);
  if (release_pages) {
    src.advise_dontneed(v.data, v.bytes);
    os::trim_working_set(std::size_t(256) << 20);
  }
}

void append_embed_specs(std::vector<TensorSpec>& specs, const std::string& lm, std::size_t vocab_rows, int hidden) {
  const auto vr = static_cast<std::int64_t>(vocab_rows);
  specs.push_back({lm + "embed_tokens.weight", "I8", {vr, hidden}, std::uint64_t(vocab_rows) * std::uint64_t(hidden)});
  specs.push_back({lm + "embed_tokens.weight_scale", "F32", {vr, 1}, std::uint64_t(vocab_rows) * sizeof(float)});
}

Safetensors open_export_source(const fs::path& checkpoint) {
  Safetensors src(checkpoint);
  if (!is_qwen3vl_checkpoint(src)) throw std::runtime_error(checkpoint.string() + ": not a Qwen3-VL checkpoint");
  if (is_w4a8_checkpoint(src) || is_nvfp4_checkpoint(src))
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already quantized");
  return src;
}

template <class CarveFn>
void carve_arena(Arena& scratch, CarveFn&& carve) {
  Bump meas = Bump::measure();
  carve(meas);
  scratch.resize(meas.bytes());
  Bump bump = Bump::over(scratch.at(0), scratch.capacity());
  carve(bump);
}

void log_export_progress(const char* tag, int layer, int total_layers, std::chrono::steady_clock::time_point t0) {
  if ((layer + 1) % 10 == 0 || layer + 1 == total_layers) {
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    log(tag, std::format("exporting [{}/{}] ({:.1f} s)", layer + 1, total_layers, sec));
  }
}

template <class WalkSize, class WalkLoad, class PostPack>
AllocatedHost load_host_layers(const Safetensors& checkpoint, const Config& cfg, WeightPrecision precision,
                               int v_pieces, const char* tag, bool allow_pin, WalkSize&& walk_size,
                               WalkLoad&& walk_load, PostPack&& post_pack, bool force_release_pages = false) {
  const std::string lm(cfg.lm_root());
  AllocatedHost alloc = allocate_host(cfg, precision, v_pieces, walk_size, allow_pin);
  load_final_norm(checkpoint, cfg, alloc.host);
  if (!alloc.host.is_pinned()) {
    Placer view(std::vector<std::byte*>(std::size_t(v_pieces + cfg.layers), nullptr), &checkpoint);
    if (v_pieces > 0) walk_vision(view, cfg, v_pieces);
    for (int layer = 0; layer < cfg.layers; ++layer)
      walk_load(view, v_pieces + layer, lm + "layers." + std::to_string(layer) + ".", false);
    alloc.host.pieces.copies = view.take_copies();
    return alloc;
  }
  Placer loading(alloc.bases, &checkpoint);
  if (v_pieces > 0) walk_vision(loading, cfg, v_pieces);
  for (int layer = 0; layer < cfg.layers; ++layer)
    walk_load(loading, v_pieces + layer, lm + "layers." + std::to_string(layer) + ".", true);
  const std::vector<HostCopy> copies = to_host_copies(checkpoint, loading.jobs());
  const bool used_mmap = std::any_of(copies.begin(), copies.end(),
                                     [](const HostCopy& c) { return detail::source_uses_mmap(c.src); });
  PinnedUploader loader(tag);
  loader.read_host_batch(copies);
  post_pack();
  if (used_mmap || force_release_pages) release_checkpoint_pages(checkpoint);
  return alloc;
}

void load_vision_pieces(const Safetensors& checkpoint, const Config& cfg, int v_pieces, const PieceLayout& lay,
                        LayerTable& store, PinnedUploader& loader) {
  if (v_pieces <= 0) return;
  std::vector<std::byte> vis_buf;
  std::vector<std::byte*> bases(lay.starts.size(), nullptr);
  if (store.spilled()) {
    std::size_t vis_total = 0;
    for (int p = 0; p < v_pieces; ++p) vis_total += round_up(lay.ends[std::size_t(p)], k_align);
    vis_buf.resize(vis_total);
    for (int p = 0; p < v_pieces; ++p) bases[std::size_t(p)] = vis_buf.data() + lay.starts[std::size_t(p)];
  } else {
    for (int p = 0; p < v_pieces; ++p) bases[std::size_t(p)] = store.stage(p);
  }
  Placer vp(bases, &checkpoint);
  walk_vision(vp, cfg, v_pieces);
  loader.read_host_batch(to_host_copies(checkpoint, vp.jobs()));
  for (int p = 0; p < v_pieces; ++p) store.commit(p, bases[std::size_t(p)]);
}

void bind_packed_cache(Host& host, const PieceLayout& lay, std::shared_ptr<const os::MappedFile> mf) {
  host.pieces.slot_bytes = lay.slot;
  host.pieces.copies.resize(lay.starts.size());
  for (std::size_t p = 0; p < lay.starts.size(); ++p) {
    host.pieces.copies[p] = {{mf->data() + sizeof(PackedCacheHeader) + lay.starts[p], 0, lay.ends[p], mf.get()}};
  }
  host.mapped_files.push_back(std::move(mf));
}

template <class PackLayerFn>
bool load_packed_layers(const Safetensors& checkpoint, const Config& cfg, int v_pieces, const PieceLayout& lay,
                        const PackedCacheSpec& spec, const fs::path& spill_dir, bool allow_pin, const char* pack_tag,
                        Host& host, PackLayerFn&& pack_layer) {
  if (os::prefers_nvme_spill(lay.total)) {
    if (auto mf = PackedLayerCache::open_mapped(spec, lay.total)) {
      bind_packed_cache(host, lay, std::move(mf));
      return true;
    }
    if (auto writer = PackedLayerCache::Writer::open(spec, lay.total)) {
      PinnedUploader loader(pack_tag);
      bool ok = true;
      if (v_pieces > 0) {
        std::size_t vis_total = 0;
        for (int p = 0; p < v_pieces; ++p) vis_total += round_up(lay.ends[std::size_t(p)], k_align);
        std::vector<std::byte> vis_buf(vis_total, std::byte{0});
        std::vector<std::byte*> bases(lay.starts.size(), nullptr);
        for (int p = 0; p < v_pieces; ++p) bases[std::size_t(p)] = vis_buf.data() + lay.starts[std::size_t(p)];
        Placer vp(bases, &checkpoint);
        walk_vision(vp, cfg, v_pieces);
        loader.read_host_batch(to_host_copies(checkpoint, vp.jobs()));
        for (int p = 0; p < v_pieces && ok; ++p)
          ok = writer->write_piece(bases[std::size_t(p)], lay.ends[std::size_t(p)]);
      }
      std::size_t max_lm = 0;
      for (int layer = 0; layer < cfg.layers; ++layer)
        max_lm = std::max(max_lm, lay.ends[std::size_t(v_pieces + layer)]);
      std::vector<std::byte> stage_mem(max_lm + k_align, std::byte{0});
      auto* stage =
          reinterpret_cast<std::byte*>(round_up(reinterpret_cast<std::uintptr_t>(stage_mem.data()), k_align));
      for (int layer = 0; layer < cfg.layers && ok; ++layer) {
        const int idx = v_pieces + layer;
        pack_layer(layer, idx, stage, loader);
        ok = writer->write_piece(stage, lay.ends[std::size_t(idx)]);
        if ((layer + 1) % 4 == 0) release_checkpoint_pages(checkpoint);
      }
      release_checkpoint_pages(checkpoint);
      if (ok && writer->finish()) {
        if (auto mf = PackedLayerCache::open_mapped(spec, lay.total)) {
          bind_packed_cache(host, lay, std::move(mf));
          return false;
        }
      }
    }
  }

  host.store = LayerTable::open(lay.ends, spill_dir);
  bool hit = false;
  if (!host.store.spilled()) hit = PackedLayerCache::load_ram(spec, host.store.ram()->data(), lay.total);
  if (!hit) {
    PinnedUploader loader(pack_tag);
    load_vision_pieces(checkpoint, cfg, v_pieces, lay, host.store, loader);
    for (int layer = 0; layer < cfg.layers; ++layer) {
      const int idx = v_pieces + layer;
      pack_layer(layer, idx, host.store.stage(idx), loader);
      host.store.commit(idx);
      if (host.store.spilled() && (layer + 1) % 4 == 0) release_checkpoint_pages(checkpoint);
    }
    release_checkpoint_pages(checkpoint);
    if (!host.store.spilled()) PackedLayerCache::save_ram(spec, host.store.ram()->data(), lay.total);
  }
  try_pin_table(host.store, allow_pin);
  host.pieces = host.store.pieces();
  return hit;
}

void enqueue_comfy_nvfp4_layer(const Safetensors& checkpoint, const Config& cfg, const std::string& p,
                               std::byte* layer_base, bool has_pre_scale, std::vector<HostCopy>& copies,
                               std::vector<ComfyCodeSlice>& code_slices, std::vector<ComfyScaleJob>& scale_jobs,
                               std::vector<PreScaleJob>& pre_scale_jobs) {
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  constexpr std::size_t k_code_chunk_bytes = std::size_t(4) << 20;
  LayerNvfp4 l = layer_nvfp4_at(layer_base, 0, true, has_pre_scale, cfg);
  auto queue_norm = [&](const __nv_bfloat16* dst_ptr, const std::string& name, int count) {
    const TensorView& tv = expect_tensor(checkpoint, name, Dtype::bf16, {count});
    copies.push_back({const_cast<__nv_bfloat16*>(dst_ptr), checkpoint.slice(tv.data, tv.bytes)});
  };
  struct SplitSpec { const char* suffix; int row_offset, rows; };
  auto queue_group = [&](linear::Weight& dst, std::initializer_list<SplitSpec> splits) {
    float s2_common = 0.0f;
    std::array<float, 3> s2_vals{};
    std::size_t idx = 0;
    for (const SplitSpec& sp : splits) {
      const float s2 = read_scalar_f32(checkpoint, p + sp.suffix + ".weight_scale_2");
      s2_vals[idx++] = s2;
      s2_common = std::max(s2_common, s2);
    }
    *dst.scale = s2_common;
    idx = 0;
    for (const SplitSpec& sp : splits) {
      const std::string base = p + sp.suffix;
      const TensorView& wv = expect_tensor(checkpoint, base + ".weight", Dtype::u8, {sp.rows, dst.cols / 2});
      const TensorView& sv = expect_tensor(checkpoint, base + ".weight_scale", Dtype::f8_e4m3,
                                           {sp.rows, dst.cols / linear::nvfp4::k_block_elems});
      const auto* src_u8 = reinterpret_cast<const std::uint8_t*>(wv.data);
      auto* dst_u8 = static_cast<std::uint8_t*>(dst.codes) + std::size_t(sp.row_offset) * (dst.cols / 2);
      for (std::size_t off = 0; off < wv.bytes; off += k_code_chunk_bytes)
        code_slices.push_back({src_u8 + off, dst_u8 + off, std::min(k_code_chunk_bytes, wv.bytes - off)});
      const float s2 = s2_vals[idx++];
      const float ratio = (s2 == s2_common || s2_common <= 0.0f) ? 1.0f : (s2 / s2_common);
      scale_jobs.push_back({reinterpret_cast<const std::uint8_t*>(sv.data),
                            reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(dst.block_scale)), sp.rows,
                            dst.cols, sp.row_offset, dst.rows, ratio});
    }
  };
  queue_norm(l.ln1, p + "input_layernorm.weight", cfg.hidden);
  queue_norm(l.ln2, p + "post_attention_layernorm.weight", cfg.hidden);
  if (cfg.has_qk_norm) {
    queue_norm(l.q_norm, p + "self_attn.q_norm.weight", cfg.head_dim);
    queue_norm(l.k_norm, p + "self_attn.k_norm.weight", cfg.head_dim);
  }
  queue_group(l.qkv, {{"self_attn.q_proj", 0, q}, {"self_attn.k_proj", q, kv}, {"self_attn.v_proj", q + kv, kv}});
  queue_group(l.o, {{"self_attn.o_proj", 0, cfg.hidden}});
  queue_group(l.gate_up, {{"mlp.gate_proj", 0, cfg.ffn}, {"mlp.up_proj", cfg.ffn, cfg.ffn}});
  queue_group(l.down, {{"mlp.down_proj", 0, cfg.hidden}});
  if (has_pre_scale) {
    auto queue_pre = [&](const std::string& name, const __nv_bfloat16* dst_ptr, int cols) {
      const __nv_bfloat16* src_ptr = nullptr;
      if (checkpoint.has(name))
        src_ptr = reinterpret_cast<const __nv_bfloat16*>(expect_tensor(checkpoint, name, Dtype::bf16, {cols}).data);
      pre_scale_jobs.push_back({src_ptr, const_cast<__nv_bfloat16*>(dst_ptr), cols});
    };
    queue_pre(p + "self_attn.o_proj.pre_quant_scale", l.o.smooth_scale, q);
    queue_pre(p + "mlp.down_proj.pre_quant_scale", l.down.smooth_scale, cfg.ffn);
  }
}

void run_comfy_nvfp4_jobs(PinnedUploader& loader, const std::vector<HostCopy>& copies,
                          const std::vector<ComfyCodeSlice>& code_slices,
                          const std::vector<ComfyScaleJob>& scale_jobs,
                          const std::vector<PreScaleJob>& pre_scale_jobs) {
  loader.read_host_batch(copies);
  run_parallel(k_pack_threads, code_slices.size(), [&](std::size_t i) {
    detail::swap_fp4_nibbles(code_slices[i].src, code_slices[i].dst, code_slices[i].bytes);
  });
  run_parallel(k_pack_threads, scale_jobs.size(), [&](std::size_t i) {
    const ComfyScaleJob& j = scale_jobs[i];
    detail::repack_swizzled_nvfp4_scales(j.src_swizzled, j.dst_packed, j.src_rows, j.cols, j.dst_row_offset,
                                         j.dst_total_rows, j.scale_ratio);
  });
  run_parallel(k_pack_threads, pre_scale_jobs.size(), [&](std::size_t i) {
    const PreScaleJob& j = pre_scale_jobs[i];
    if (j.src) detail::invert_pre_quant_scale(j.src, j.dst, j.cols);
    else std::fill(j.dst, j.dst + j.cols, detail::f32_to_bf16(1.0f));
  });
}

void run_w4_pack_jobs(const Safetensors& checkpoint, PinnedUploader& loader, const std::vector<Job>& jobs,
                      const std::vector<W4Job>& w4_jobs) {
  struct Slice { const W4Job* job; int row_begin, row_end; };
  std::vector<Slice> slices;
  for (const W4Job& j : w4_jobs)
    for (int r = 0; r < j.rows; r += 1024) slices.push_back({&j, r, std::min(j.rows, r + 1024)});
  loader.read_host_batch(to_host_copies(checkpoint, jobs));
  run_parallel(k_pack_threads, slices.size(),
               [&](std::size_t i) { pack_w4_rows(*slices[i].job, slices[i].row_begin, slices[i].row_end); });
}

Host load_comfy_nvfp4(const Safetensors& checkpoint, const Config& cfg, WeightPrecision precision, bool load_vision,
                      bool allow_pin, const fs::path& spill_dir) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string lm(cfg.lm_root());
  bool has_pre_scale = false;
  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = lm + "layers." + std::to_string(layer) + ".";
    for (const char* unexpected :
         {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"}) {
      if (checkpoint.has(p + unexpected + ".pre_quant_scale")) {
        throw std::runtime_error(checkpoint.path().string() + ": unsupported pre_quant_scale on " + p + unexpected);
      }
    }
    has_pre_scale = has_pre_scale || checkpoint.has(p + "self_attn.o_proj.pre_quant_scale") ||
                    checkpoint.has(p + "mlp.down_proj.pre_quant_scale");
  }

  const int v_pieces = pick_vision_pieces(cfg, load_vision, true);
  const PieceLayout lay = measure_pieces(cfg, v_pieces, [&](Placer& p, int slot) {
    walk_layer_nvfp4(p, slot, "", cfg, 0, true, has_pre_scale);
  });
  const PackedCacheSpec spec = comfy_nvfp4_cache_spec(checkpoint.path(), load_vision, has_pre_scale);
  Host host;
  host.precision = precision;
  host.vision_piece_count = v_pieces;
  host.nvfp4_hadamard = 0;
  host.nvfp4_scales_packed = true;
  host.nvfp4_has_pre_scale = has_pre_scale;
  load_final_norm(checkpoint, cfg, host);

  std::vector<HostCopy> copies;
  std::vector<ComfyCodeSlice> code_slices;
  std::vector<ComfyScaleJob> scale_jobs;
  std::vector<PreScaleJob> pre_scale_jobs;
  const bool hit = load_packed_layers(
      checkpoint, cfg, v_pieces, lay, spec, spill_dir, allow_pin, "text_nvfp4_comfy_load", host,
      [&](int layer, int, std::byte* dst, PinnedUploader& loader) {
        copies.clear(), code_slices.clear(), scale_jobs.clear(), pre_scale_jobs.clear();
        enqueue_comfy_nvfp4_layer(checkpoint, cfg, lm + "layers." + std::to_string(layer) + ".", dst, has_pre_scale,
                                  copies, code_slices, scale_jobs, pre_scale_jobs);
        run_comfy_nvfp4_jobs(loader, copies, code_slices, scale_jobs, pre_scale_jobs);
      });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char* host_kind = !host.store ? "mmap"
                                      : (host.store.spilled() ? "spill" : (host.is_pinned() ? "pinned" : "pageable"));
  log("text_nvfp4",
      std::format("layout=comfy_awq mode={} host={} gb={:.2f} slot_mb={:.1f} pre_scale={} load_s={:.2f} cache={}",
                  hit ? "cache_hit" : "packed", host_kind, double(lay.total) / 1e9, double(lay.slot) / 1048576.0,
                  has_pre_scale ? "yes" : "no", sec, spec.path.empty() ? "off" : spec.path.filename().string()));
  return host;
}

template <class T>
void json_num(const nlohmann::json& j, const char* key, T& dst) {
  if (!j.contains(key)) return;
  if constexpr (std::is_integral_v<T>) {
    if (j[key].is_number_integer()) dst = j[key].get<T>();
  } else {
    if (j[key].is_number()) dst = j[key].get<T>();
  }
}

void apply_rope_json(const nlohmann::json& rs, Config& cfg) {
  if (!rs.is_object()) return;
  json_num(rs, "rope_theta", cfg.rope_theta);
  if (rs.contains("mrope_section") && rs["mrope_section"].is_array() && rs["mrope_section"].size() == 3)
    cfg.mrope_section = {rs["mrope_section"][0].get<int>(), rs["mrope_section"][1].get<int>(),
                         rs["mrope_section"][2].get<int>()};
  if (rs.contains("mrope_interleaved") && rs["mrope_interleaved"].is_boolean()) {
    cfg.mrope_interleaved = rs["mrope_interleaved"].get<bool>();
  } else if ((rs.contains("type") && rs["type"].is_string() && rs["type"].get<std::string>() == "mrope") ||
             (rs.contains("rope_type") && rs["rope_type"].is_string() && rs["rope_type"].get<std::string>() == "mrope")) {
    cfg.mrope_interleaved = false;
  }
}

void apply_config_json(const Safetensors& st, Config& cfg, int q_rows, int kv_rows) {
  std::error_code ec;
  const fs::path base_dir = fs::is_directory(st.path(), ec) ? st.path() : st.path().parent_path();
  const fs::path cfg_json = base_dir / "config.json";
  std::ifstream in(cfg_json, std::ios::binary);
  if (!in) return;
  const nlohmann::json j = nlohmann::json::parse(in);
  if (!j.is_object()) return;

  const nlohmann::json& tc = (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
  json_num(tc, "rms_norm_eps", cfg.rms_eps);
  json_num(tc, "rope_theta", cfg.rope_theta);
  if (tc.contains("rope_scaling")) apply_rope_json(tc["rope_scaling"], cfg);
  if (tc.contains("rope_parameters")) apply_rope_json(tc["rope_parameters"], cfg);

  if (tc.contains("num_attention_heads") && tc["num_attention_heads"].is_number_integer() &&
      tc.contains("hidden_size") && tc["hidden_size"].is_number_integer()) {
    const int j_q_heads = tc["num_attention_heads"].get<int>(), j_hidden = tc["hidden_size"].get<int>();
    int j_head_dim = j_q_heads > 0 ? j_hidden / j_q_heads : 0;
    json_num(tc, "head_dim", j_head_dim);
    if (!cfg.has_qk_norm && j_head_dim > 0) {
      cfg.head_dim = j_head_dim;
      cfg.q_heads = q_rows / cfg.head_dim;
      cfg.kv_heads = kv_rows / cfg.head_dim;
    }
    if (j_hidden != cfg.hidden || j_head_dim != cfg.head_dim || j_q_heads != cfg.q_heads)
      throw std::runtime_error(cfg_json.string() + ": text_config dimensions mismatch safetensors weights");
    int j_kv = cfg.kv_heads;
    json_num(tc, "num_key_value_heads", j_kv);
    if (j_kv != cfg.kv_heads)
      throw std::runtime_error(cfg_json.string() + ": num_key_value_heads mismatch safetensors weights");
  }

  if (cfg.has_vision() && j.contains("vision_config") && j["vision_config"].is_object()) {
    const nlohmann::json& vc = j["vision_config"];
    if (vc.contains("num_heads") && vc["num_heads"].is_number_integer()) {
      cfg.vision_heads = vc["num_heads"].get<int>();
      cfg.vision_head_dim = cfg.vision_heads > 0 ? cfg.vision_hidden / cfg.vision_heads : 0;
    }
    json_num(vc, "patch_size", cfg.patch_size);
    json_num(vc, "spatial_merge_size", cfg.spatial_merge);
    if (vc.contains("deepstack_visual_indexes") && vc["deepstack_visual_indexes"].is_array()) {
      const auto& arr = vc["deepstack_visual_indexes"];
      if (arr.size() > 4) throw std::runtime_error(cfg_json.string() + ": deepstack_visual_indexes exceeds 4");
      cfg.deepstack_blocks = {};
      cfg.deepstack_count = int(arr.size());
      for (std::size_t i = 0; i < arr.size(); ++i) cfg.deepstack_blocks[i] = arr[i].get<int>();
    }
  }
}

void apply_metadata_overrides(const Safetensors& st, Config& cfg) {
  const auto& meta = st.metadata();
  if (const auto it = meta.find("rope_theta"); it != meta.end() && !it->second.empty())
    cfg.rope_theta = std::stof(it->second);
  if (const auto it = meta.find("tela_config"); it != meta.end() && !it->second.empty()) {
    const nlohmann::json j = nlohmann::json::parse(it->second);
    if (j.is_object()) {
      json_num(j, "rms_eps", cfg.rms_eps);
      json_num(j, "rope_theta", cfg.rope_theta);
      apply_rope_json(j, cfg);
    }
  }
}

}

Config Config::load(const Safetensors& st) {
  const auto prefix = detect_key_prefix(st);
  if (!prefix) {
    throw std::runtime_error(st.path().string() +
                             ": not a Qwen-VL checkpoint (missing layer 0 input_layernorm.weight)");
  }

  Config cfg{};
  cfg.key_prefix = *prefix;
  const std::string lm(cfg.lm_root());
  const std::string p0 = lm + "layers.0.";

  while (st.has(lm + "layers." + std::to_string(cfg.layers) + ".input_layernorm.weight")) ++cfg.layers;
  if (cfg.layers <= 0) throw std::runtime_error(st.path().string() + ": no LM layers found");

  const TensorView& emb = st.at(lm + "embed_tokens.weight");
  if (emb.shape.size() != 2) throw std::runtime_error(st.path().string() + ": embed_tokens.weight must be rank 2");
  cfg.vocab = int(emb.shape[0]);
  cfg.hidden = int(emb.shape[1]);
  cfg.has_final_norm = st.has(lm + "norm.weight");
  cfg.has_qk_norm = st.has(p0 + "self_attn.q_norm.weight") && st.has(p0 + "self_attn.k_norm.weight");
  cfg.has_qkv_bias = st.has(p0 + "self_attn.q_proj.bias") || st.has(p0 + "self_attn.qkv_proj.bias");

  if (cfg.has_qk_norm) {
    const TensorView& qn = st.at(p0 + "self_attn.q_norm.weight");
    if (qn.shape.size() != 1) throw std::runtime_error(st.path().string() + ": q_norm.weight must be rank 1");
    cfg.head_dim = int(qn.shape[0]);
  } else {
    cfg.head_dim = k_head_dim;
  }

  int q_rows = 0, kv_rows = 0;
  if (st.has(p0 + "self_attn.q_proj.weight")) {
    q_rows = int(st.at(p0 + "self_attn.q_proj.weight").shape[0]);
    kv_rows = int(st.at(p0 + "self_attn.k_proj.weight").shape[0]);
  } else if (st.has(p0 + "self_attn.qkv_proj.q_weight") || st.has(p0 + "self_attn.qkv_proj.weight")) {
    const bool is_w4 = st.has(p0 + "self_attn.qkv_proj.q_weight");
    const TensorView& qkv = st.at(p0 + (is_w4 ? "self_attn.qkv_proj.q_weight" : "self_attn.qkv_proj.weight"));
    const TensorView& o = st.at(p0 + (is_w4 ? "self_attn.o_proj.q_weight" : "self_attn.o_proj.weight"));
    q_rows = int(o.shape[1]) * (o.dtype == Dtype::u8 ? 2 : 1);
    kv_rows = (int(qkv.shape[0]) - q_rows) / 2;
  } else {
    throw std::runtime_error(st.path().string() + ": missing layer 0 self_attn q_proj/qkv_proj");
  }
  if (cfg.head_dim > 0) {
    cfg.q_heads = q_rows / cfg.head_dim;
    cfg.kv_heads = kv_rows / cfg.head_dim;
  }

  if (st.has(p0 + "mlp.gate_proj.weight")) {
    cfg.ffn = int(st.at(p0 + "mlp.gate_proj.weight").shape[0]);
  } else if (st.has(p0 + "mlp.gate_up_proj.q_weight")) {
    cfg.ffn = int(st.at(p0 + "mlp.gate_up_proj.q_weight").shape[0]) / 2;
  } else if (st.has(p0 + "mlp.gate_up_proj.weight")) {
    cfg.ffn = int(st.at(p0 + "mlp.gate_up_proj.weight").shape[0]) / 2;
  } else {
    throw std::runtime_error(st.path().string() + ": missing layer 0 mlp gate_proj/gate_up_proj");
  }

  if (!cfg.has_qk_norm && cfg.has_qkv_bias) {
    cfg.rope_theta = 1e6f;
    cfg.mrope_section = {16, 24, 24};
    cfg.mrope_interleaved = false;
    cfg.rms_eps = 1e-6f;
  } else {
    cfg.rope_theta = 5e6f;
    cfg.mrope_section = {24, 20, 20};
    cfg.mrope_interleaved = true;
    cfg.rms_eps = 1e-6f;
  }

  cfg.visual_under_model = st.has("model.visual.patch_embed.proj.weight");
  const std::string vis(cfg.visual_root());
  if (st.has(vis + "patch_embed.proj.weight") && st.has(vis + "blocks.0.mlp.linear_fc1.weight")) {
    const TensorView& pv = st.at(vis + "patch_embed.proj.weight");
    if (pv.shape.size() == 5) {
      cfg.vision_hidden = int(pv.shape[0]);
      cfg.temporal_patch = int(pv.shape[2]);
      cfg.patch_size = int(pv.shape[3]);
      while (st.has(vis + "blocks." + std::to_string(cfg.vision_blocks) + ".attn.qkv.weight")) ++cfg.vision_blocks;
      cfg.vision_ffn = int(st.at(vis + "blocks.0.mlp.linear_fc1.weight").shape[0]);
      if (st.has(vis + "pos_embed.weight")) {
        cfg.pos_grid = int(std::lround(std::sqrt(double(st.at(vis + "pos_embed.weight").shape[0]))));
      }
      if (st.has(vis + "merger.linear_fc1.weight") && cfg.vision_hidden > 0) {
        const int mcols = int(st.at(vis + "merger.linear_fc1.weight").shape[0]);
        if (mcols >= cfg.vision_hidden) {
          cfg.spatial_merge = int(std::lround(std::sqrt(double(mcols) / double(cfg.vision_hidden))));
        }
      }
      while (cfg.deepstack_count < 4 &&
             st.has(vis + "deepstack_merger_list." + std::to_string(cfg.deepstack_count) + ".linear_fc1.weight")) {
        ++cfg.deepstack_count;
      }
      if (cfg.deepstack_count == 3) {
        cfg.deepstack_blocks = (cfg.vision_blocks == 24) ? std::array<int, 4>{5, 11, 17, 0}
                                                         : std::array<int, 4>{8, 16, 24, 0};
      }
      cfg.vision_heads = 16;
      cfg.vision_head_dim = cfg.vision_hidden / cfg.vision_heads;
    }
  }

  apply_config_json(st, cfg, q_rows, kv_rows);
  apply_metadata_overrides(st, cfg);

  if (cfg.hidden <= 0 || (cfg.hidden % 256) != 0)
    throw std::runtime_error("text_encoder: hidden must be a positive multiple of 256, got " +
                             std::to_string(cfg.hidden));
  if (cfg.head_dim != k_head_dim)
    throw std::runtime_error("text_encoder: unsupported head_dim " + std::to_string(cfg.head_dim) +
                             " (expected 128)");
  if (cfg.q_heads <= 0 || cfg.kv_heads <= 0 || (cfg.q_heads % cfg.kv_heads) != 0 ||
      q_rows != cfg.q_dim() || kv_rows != cfg.kv_dim()) {
    throw std::runtime_error("text_encoder: invalid GQA heads " + std::to_string(cfg.q_heads) + "/" +
                             std::to_string(cfg.kv_heads));
  }
  if (cfg.ffn <= 0 || (cfg.ffn % 8) != 0)
    throw std::runtime_error("text_encoder: ffn must be a positive multiple of 8, got " + std::to_string(cfg.ffn));
  if (cfg.mrope_section[0] + cfg.mrope_section[1] + cfg.mrope_section[2] != cfg.head_dim / 2)
    throw std::runtime_error("text_encoder: mrope_section sum must equal head_dim/2 (64)");
  if (cfg.has_vision()) {
    if (cfg.vision_hidden <= 0 || (cfg.vision_hidden % 2) != 0 || cfg.vision_heads <= 0 ||
        (cfg.vision_hidden % cfg.vision_heads) != 0 || cfg.vision_head_dim != cfg.vision_hidden / cfg.vision_heads ||
        (cfg.vision_head_dim % 4) != 0 || cfg.patch_size <= 0 || cfg.temporal_patch <= 0 || cfg.spatial_merge <= 0 ||
        cfg.pos_grid <= 0) {
      throw std::runtime_error("text_encoder: invalid vision tower dimensions");
    }
  }
  return cfg;
}

std::vector<VisionStage> vision_schedule(const Config& cfg, int v_pieces) {
  if (v_pieces <= 0 || !cfg.has_vision()) return {};
  if (v_pieces == k_vision_pieces_w4 && is_32b_vision_layout(cfg)) {
    return {
        {0, 8, -1, 0, 0, false},
        {8, 9, 0, 9, 13, false},
        {13, 17, 1, 17, 18, false},
        {18, 25, -1, 0, 0, false},
        {25, 25, 2, 25, 27, true},
    };
  }
  if (v_pieces == vision_pieces && cfg.deepstack_count == 3) {
    return {
        {0, cfg.deepstack_blocks[0] + 1, 0, 0, 0, false},
        {cfg.deepstack_blocks[0] + 1, cfg.deepstack_blocks[1] + 1, 1, 0, 0, false},
        {cfg.deepstack_blocks[1] + 1, cfg.deepstack_blocks[2] + 1, 2, cfg.deepstack_blocks[2] + 1, cfg.vision_blocks,
         true},
    };
  }
  if (v_pieces == vision_pieces && cfg.deepstack_count == 0) {
    const int b1 = cfg.vision_blocks / 3;
    const int b2 = (2 * cfg.vision_blocks) / 3;
    return {
        {0, b1, -1, 0, 0, false},
        {b1, b2, -1, 0, 0, false},
        {b2, cfg.vision_blocks, -1, 0, 0, true},
    };
  }
  throw std::invalid_argument("vision_schedule: unsupported vision piece count " + std::to_string(v_pieces));
}

namespace detail {

EmbedMeta read_embed_meta(const Safetensors& checkpoint) {
  const std::string base = checkpoint.has("model.language_model.embed_tokens.weight") ? "model.language_model.embed_tokens"
                                                                                      : "model.embed_tokens";
  const TensorView& tv = checkpoint.at(base + ".weight");
  if ((tv.dtype != Dtype::bf16 && tv.dtype != Dtype::i8) || tv.shape.size() != 2 || tv.shape[1] <= 0 ||
      (tv.shape[1] % 256) != 0) {
    throw std::runtime_error("text encoder: " + base + ".weight must be BF16 or I8 [*, hidden%256==0], got " +
                             std::string(dtype_name(tv.dtype)));
  }
  const ByteSource sl = checkpoint.slice(tv);
  if (!sl.file) throw std::runtime_error("text encoder: " + base + ".weight not backed by checkpoint file");
  EmbedMeta out;
  out.dtype = tv.dtype;
  out.shard_path = sl.file->path();
  out.offset_bytes = sl.offset_bytes;
  out.vocab_rows = static_cast<std::size_t>(tv.shape[0]);
  out.hidden = int(tv.shape[1]);
  if (tv.dtype == Dtype::i8) {
    const std::string cq_key = base + ".comfy_quant";
    if (checkpoint.has(cq_key)) {
      const TensorView& cq = checkpoint.at(cq_key);
      const auto* p = reinterpret_cast<const char*>(cq.data);
      const auto cq_json = nlohmann::json::parse(p, p + cq.bytes, nullptr, false);
      if (cq_json.is_object() && cq_json.value("convrot", false)) {
        throw std::runtime_error(
            "text_encoder: embed_tokens uses unsupported ComfyUI convrot-256 int8 rotation; "
            "use official BF16 or a canonical tela W4A8/NVFP4 checkpoint (see issue #99)");
      }
    }
    const TensorView& sv = checkpoint.at(base + ".weight_scale");
    const bool is_scalar = sv.bytes == sizeof(float) &&
                           (sv.shape.empty() || (sv.shape.size() == 1 && sv.shape[0] == 1) ||
                            (sv.shape.size() == 2 && sv.shape[0] == 1 && sv.shape[1] == 1));
    const bool is_per_row = (sv.shape.size() == 1 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows) ||
                            (sv.shape.size() == 2 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows &&
                             sv.shape[1] == 1);
    if (sv.dtype != Dtype::f32 || (!is_scalar && !is_per_row)) {
      throw std::runtime_error("text encoder: " + base + ".weight_scale must be scalar or per-row F32 [" +
                               std::to_string(out.vocab_rows) + "] / [" + std::to_string(out.vocab_rows) + ", 1]");
    }
    if (is_scalar) {
      float s = 0.0f;
      std::memcpy(&s, sv.data, sizeof(s));
      out.scales.assign(out.vocab_rows, s);
    } else {
      out.scales.resize(out.vocab_rows);
      std::memcpy(out.scales.data(), sv.data, out.vocab_rows * sizeof(float));
    }
  }
  return out;
}

float quant_embed_int8(const __nv_bfloat16* src, std::int8_t* dst, int cols) {
  float max_abs = 0.0f;
  for (int c = 0; c < cols; ++c) max_abs = std::max(max_abs, std::fabs(bf16_to_f32(src[c])));
  if (!(max_abs > 0.0f)) {
    std::memset(dst, 0, static_cast<std::size_t>(cols));
    return 1.0f;
  }
  const float scale = max_abs / 127.0f;
  const float inv_scale = 127.0f / max_abs;
  for (int c = 0; c < cols; ++c) {
    const int q = std::clamp(static_cast<int>(std::lrintf(bf16_to_f32(src[c]) * inv_scale)), -127, 127);
    dst[c] = static_cast<std::int8_t>(q);
  }
  return scale;
}

void dequant_embed_int8(const std::int8_t* src, float scale, __nv_bfloat16* dst, int cols) {
  for (int c = 0; c < cols; ++c) dst[c] = f32_to_bf16(static_cast<float>(src[c]) * scale);
}

bool is_comfy_nvfp4_checkpoint(const Safetensors& checkpoint) {
  const auto prefix = detect_key_prefix(checkpoint);
  if (!prefix) return false;
  const std::string key = std::string(lm_root_of(*prefix)) + "layers.0.self_attn.q_proj";
  return !is_native_nvfp4_checkpoint(checkpoint) &&
         quant::has_quant_blocks(checkpoint, quant::Format::nvfp4, key, k_empty_root);
}

void swap_fp4_nibbles(const std::uint8_t* src, std::uint8_t* dst, std::size_t bytes) {
  std::size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    std::uint64_t w = 0;
    std::memcpy(&w, src + i, sizeof(w));
    w = ((w & 0x0F0F0F0F0F0F0F0Full) << 4) | ((w & 0xF0F0F0F0F0F0F0F0ull) >> 4);
    std::memcpy(dst + i, &w, sizeof(w));
  }
  for (; i < bytes; ++i) dst[i] = static_cast<std::uint8_t>((src[i] >> 4) | (src[i] << 4));
}

void repack_swizzled_nvfp4_scales(const std::uint8_t* src_swizzled, std::uint32_t* dst_packed_k64n, int src_rows,
                                  int cols, int dst_row_offset, int dst_total_rows, float scale_ratio) {
  if (src_rows <= 0 || cols <= 0 || (cols % linear::nvfp4::k_mma_k) != 0 || dst_row_offset < 0 ||
      dst_row_offset + src_rows > dst_total_rows) {
    throw std::invalid_argument("repack_swizzled_nvfp4_scales: invalid shape or offset");
  }
  const int k64 = cols / linear::nvfp4::k_mma_k;
  const int row_blocks = (src_rows + 127) / 128;
  const bool rescale = (scale_ratio != 1.0f);
  auto transform_word = [&](std::uint32_t word) -> std::uint32_t {
    if (!rescale) return word;
    std::uint32_t out = 0;
    for (int j = 0; j < 4; ++j) {
      const auto sf = static_cast<std::uint8_t>((word >> (8 * j)) & 0xFFu);
      const std::uint8_t ns = linear::nvfp4::encode_ue4m3(linear::nvfp4::decode_ue4m3(sf) * scale_ratio);
      out |= static_cast<std::uint32_t>(ns) << (8 * j);
    }
    return out;
  };
  for (int rb = 0; rb < row_blocks; ++rb) {
    const int r_base = rb * 128;
    for (int k4 = 0; k4 < k64; ++k4) {
      const auto* tile = reinterpret_cast<const std::byte*>(src_swizzled) + (std::size_t(rb) * k64 + k4) * 512;
      std::uint32_t* dst_col = dst_packed_k64n + std::size_t(k4) * dst_total_rows + dst_row_offset + r_base;
      for (int r32 = 0; r32 < 32; ++r32) {
        std::uint32_t words[4];
        std::memcpy(words, tile + std::size_t(r32) * 16, sizeof(words));
        for (int g = 0; g < 4; ++g) {
          const int local_r = g * 32 + r32;
          if (r_base + local_r < src_rows) dst_col[local_r] = transform_word(words[g]);
        }
      }
    }
  }
}

void invert_pre_quant_scale(const __nv_bfloat16* src_pre_scale, __nv_bfloat16* dst_smooth_scale, int cols) {
  for (int c = 0; c < cols; ++c) {
    const float p = bf16_to_f32(src_pre_scale[c]);
    dst_smooth_scale[c] = f32_to_bf16(p != 0.0f ? (1.0f / p) : std::numeric_limits<float>::infinity());
  }
}

}

bool is_qwen3vl_checkpoint(const Safetensors& checkpoint) {
  const auto prefix = detect_key_prefix(checkpoint);
  if (!prefix) return false;
  const std::string lm(lm_root_of(*prefix));
  if (!checkpoint.has(lm + "embed_tokens.weight")) return false;
  if (checkpoint.has(lm + "layers.0.linear_attn.A_log") || checkpoint.has(lm + "layers.0.linear_attn.in_proj_qkv.weight") ||
      checkpoint.has(lm + "layers.0.linear_attn.in_proj_qkv.packed")) return false;
  return checkpoint.has("visual.patch_embed.proj.weight") ||
         checkpoint.has("model.visual.patch_embed.proj.weight") ||
         checkpoint.has(lm + "layers.0.self_attn.q_proj.weight") ||
         checkpoint.has(lm + "layers.0.self_attn.qkv_proj.q_weight") ||
         checkpoint.has(lm + "layers.0.self_attn.qkv_proj.weight");
}

bool is_w4a8_checkpoint(const Safetensors& checkpoint) {
  const auto prefix = detect_key_prefix(checkpoint);
  if (!prefix) return false;
  const std::string lm(lm_root_of(*prefix));
  return checkpoint.has(lm + "layers.0.self_attn.qkv_proj.q_weight") &&
         checkpoint.has(lm + "layers.0.self_attn.qkv_proj.w_scale");
}

bool is_nvfp4_checkpoint(const Safetensors& checkpoint) {
  return is_native_nvfp4_checkpoint(checkpoint) || detail::is_comfy_nvfp4_checkpoint(checkpoint);
}

bool is_bf16_checkpoint(const Safetensors& checkpoint) {
  const auto prefix = detect_key_prefix(checkpoint);
  if (!prefix) return false;
  const std::string q_key = std::string(lm_root_of(*prefix)) + "layers.0.self_attn.q_proj.weight";
  return checkpoint.has(q_key) && checkpoint.at(q_key).dtype == Dtype::bf16;
}

std::size_t layer_slot_bytes(WeightPrecision precision, const Config& cfg, int w4a8_group_size, int w4a8_rank,
                             bool w4a8_has_smooth, bool nvfp4_has_pre_scale) {
  Placer sizing({nullptr});
  if (precision == WeightPrecision::bf16) walk_dense_layer<Dtype::bf16>(sizing, 0, "", cfg);
  else if (precision == WeightPrecision::int4) walk_layer_w4(sizing, 0, "", cfg);
  else if (precision == WeightPrecision::w4a8)
    walk_layer_w4a8(sizing, 0, "", cfg, w4a8_group_size, w4a8_rank, w4a8_has_smooth);
  else if (is_nvfp4_precision(precision)) walk_layer_nvfp4(sizing, 0, "", cfg, 0, true, nvfp4_has_pre_scale);
  else walk_dense_layer<Dtype::i8>(sizing, 0, "", cfg);
  return sizing.end(0);
}

Layer layer_at(const std::byte* slot, const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_dense_layer<Dtype::i8>(view, 0, "", cfg);
}

Layer layer_bf16_at(const std::byte* slot, const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_dense_layer<Dtype::bf16>(view, 0, "", cfg);
}

LayerW4 layer_w4_at(const std::byte* slot, const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_w4(view, 0, "", cfg);
}

LayerW4A8 layer_w4a8_at(const std::byte* slot, int group_size, int rank, bool has_smooth, bool, const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_w4a8(view, 0, "", cfg, group_size, rank, has_smooth);
}

LayerNvfp4 layer_nvfp4_at(const std::byte* slot, int hadamard, bool scales_packed, bool has_pre_scale,
                          const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_nvfp4(view, 0, "", cfg, hadamard, scales_packed, has_pre_scale);
}

Vision vision_at(std::span<const std::byte* const> slot_ptrs, const Config& cfg) {
  const int n = int(slot_ptrs.size());
  std::vector<std::byte*> bases(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) bases[std::size_t(i)] = const_cast<std::byte*>(slot_ptrs[std::size_t(i)]);
  Placer view(std::move(bases));
  return walk_vision(view, cfg, n);
}

Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2, const Config& cfg) {
  const std::byte* const ptrs[3] = {v0, v1, v2};
  return vision_at(ptrs, cfg);
}

Host load(const Safetensors& checkpoint, const Config& cfg, bool load_vision, bool allow_pin) {
  AllocatedHost alloc = load_host_layers(
      checkpoint, cfg, WeightPrecision::int8, pick_vision_pieces(cfg, load_vision, false), "text_load", allow_pin,
      [&](Placer& p, int slot) { walk_dense_layer<Dtype::i8>(p, slot, "", cfg); },
      [&](Placer& p, int slot, const std::string& pref, bool) { walk_dense_layer<Dtype::i8>(p, slot, pref, cfg); },
      [] {});
  if (!alloc.host.is_pinned()) {
    log("text_weights", std::format("host=mmap gb={:.2f} slot_mb={:.1f} pieces={}", double(alloc.total) / 1e9,
                                    double(alloc.host.pieces.slot_bytes) / 1048576.0,
                                    alloc.host.pieces.copies.size()));
  }
  return std::move(alloc.host);
}

Host load_bf16(const Safetensors& checkpoint, const Config& cfg, bool load_vision, bool allow_pin) {
  const auto t0 = std::chrono::steady_clock::now();
  AllocatedHost alloc = load_host_layers(
      checkpoint, cfg, WeightPrecision::bf16, pick_vision_pieces(cfg, load_vision, false), "text_bf16_load", allow_pin,
      [&](Placer& p, int slot) { walk_dense_layer<Dtype::bf16>(p, slot, "", cfg); },
      [&](Placer& p, int slot, const std::string& pref, bool) { walk_dense_layer<Dtype::bf16>(p, slot, pref, cfg); },
      [] {});
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_bf16", std::format("host={} gb={:.2f} slot_mb={:.1f} pieces={} load_s={:.2f}",
                               alloc.host.is_pinned() ? "pinned" : "mmap", double(alloc.total) / 1e9,
                               double(alloc.host.pieces.slot_bytes) / 1048576.0, alloc.host.pieces.copies.size(), sec));
  return std::move(alloc.host);
}

Host load_w4(const Safetensors& checkpoint, const Config& cfg, const fs::path& checkpoint_path, bool load_vision,
             const fs::path& spill_dir) {
  const auto t0 = std::chrono::steady_clock::now();
  const int v_pieces = pick_vision_pieces(cfg, load_vision, true);
  const std::string lm(cfg.lm_root());
  const PieceLayout lay = measure_pieces(cfg, v_pieces, [&](Placer& p, int slot) { walk_layer_w4(p, slot, "", cfg); });
  const PackedCacheSpec spec = w4_cache_spec(checkpoint_path, load_vision);
  Host host;
  host.precision = WeightPrecision::int4;
  host.vision_piece_count = v_pieces;
  load_final_norm(checkpoint, cfg, host);

  const bool hit = load_packed_layers(
      checkpoint, cfg, v_pieces, lay, spec, spill_dir, true, "text_w4_pack", host,
      [&](int layer, int idx, std::byte* dst, PinnedUploader& loader) {
        std::vector<std::byte*> bases(lay.starts.size(), nullptr);
        bases[std::size_t(idx)] = dst;
        Placer loading(bases, &checkpoint);
        std::vector<W4Job> w4_jobs;
        w4_jobs.reserve(7);
        walk_layer_w4(loading, idx, lm + "layers." + std::to_string(layer) + ".", cfg, &w4_jobs);
        run_w4_pack_jobs(checkpoint, loader, loading.jobs(), w4_jobs);
      });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char* host_kind = !host.store ? "mmap"
                                      : (host.store.spilled() ? "spill" : (host.is_pinned() ? "pinned" : "pageable"));
  log("text_w4", std::format("mode={} fmt=w4g32 host={} gb={:.2f} slot_mb={:.1f} load_s={:.2f} cache={}",
                             hit ? "cache_hit" : "packed", host_kind, double(lay.total) / 1e9,
                             double(lay.slot) / 1048576.0, sec, spec.path.empty() ? "off" : spec.path.filename().string()));
  return host;
}

Host load_w4a8(const Safetensors& checkpoint, const Config& cfg, bool load_vision, bool allow_pin) {
  const auto t0 = std::chrono::steady_clock::now();
  const W4A8ShapeInfo info = inspect_w4a8_shapes(checkpoint, cfg);
  std::vector<W4A8PrepJob> prep_jobs;
  AllocatedHost alloc = load_host_layers(
      checkpoint, cfg, WeightPrecision::w4a8, pick_vision_pieces(cfg, load_vision, true), "text_w4a8_load", allow_pin,
      [&](Placer& p, int slot) { walk_layer_w4a8(p, slot, "", cfg, info.group_size, info.rank, info.has_smooth); },
      [&](Placer& p, int slot, const std::string& pref, bool pinned) {
        walk_layer_w4a8(p, slot, pref, cfg, info.group_size, info.rank, info.has_smooth, pinned ? &prep_jobs : nullptr);
      },
      [&] {
        run_parallel(k_pack_threads, prep_jobs.size(), [&](std::size_t i) { run_w4a8_prep_job(prep_jobs[i]); });
      });
  alloc.host.w4a8_group_size = info.group_size;
  alloc.host.w4a8_rank = info.rank;
  alloc.host.w4a8_has_smooth = info.has_smooth;
  alloc.host.w4a8_weights_prepared = alloc.host.is_pinned();
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_w4a8", std::format("host={} g={} r={} smooth={} gb={:.2f} slot_mb={:.1f} load_s={:.2f}",
                               alloc.host.is_pinned() ? "pinned" : "mmap", info.group_size, info.rank,
                               info.has_smooth ? "on" : "off", double(alloc.total) / 1e9,
                               double(alloc.host.pieces.slot_bytes) / 1048576.0, sec));
  return std::move(alloc.host);
}

void export_w4a8(const fs::path& checkpoint, const fs::path& out_path, cudaStream_t stream,
                 const W4A8ExportOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  const Safetensors file = open_export_source(checkpoint);
  if (opts.group_size != 64 && opts.group_size != 128 && opts.group_size != 256)
    throw std::runtime_error("text_w4a8 export: unsupported group_size " + std::to_string(opts.group_size));
  if (opts.rank < 0 || opts.rank > linear::int4::max_rank || (opts.rank % 8) != 0)
    throw std::runtime_error("text_w4a8 export: rank must be 0..64 and multiple of 8");

  const Config cfg = Config::load(file);
  const std::string lm(cfg.lm_root()), vis(cfg.visual_root());
  const auto projs = fused_projs(cfg);
  const auto norm_sufs = lm_norm_suffixes(cfg);

  std::optional<Safetensors> act_file;
  fs::path act_path = opts.act_scales;
  if (opts.use_smooth) {
    if (act_path.empty()) {
      try {
        act_path = quant::resolve_act_scales({}, checkpoint,
                                             {.primary_filename = "qwen3vl-act-scales.safetensors",
                                              .fallback_filename = {},
                                              .model_label = "Qwen3-VL"},
                                             nullptr);
      } catch (const std::exception&) {
        act_path.clear();
      }
    }
    if (!act_path.empty()) act_file.emplace(act_path);
  }
  const bool has_smooth = act_file.has_value();

  std::unordered_map<std::string, model::hessian::LoadedEntry> hess_entries;
  if (!opts.hessians_dir.empty()) {
    for (auto& e : model::hessian::read_manifest(opts.hessians_dir)) hess_entries.emplace(e.name, std::move(e));
  }
  const bool use_hess = !hess_entries.empty();

  const std::vector<std::string> visual_names = collect_visual_names(file, vis);
  const detail::EmbedMeta embed_meta = detail::read_embed_meta(file);

  std::vector<TensorSpec> specs;
  specs.reserve(visual_names.size() + 3 + std::size_t(cfg.layers) * (norm_sufs.size() + 20));
  for (const std::string& name : visual_names) push_view_spec(specs, file, name);
  append_embed_specs(specs, lm, embed_meta.vocab_rows, cfg.hidden);
  if (cfg.has_final_norm) push_view_spec(specs, file, lm + "norm.weight");

  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = lm + "layers." + std::to_string(layer) + ".";
    for (const char* norm_name : norm_sufs) push_view_spec(specs, file, p + norm_name);
    for (const FusedProjSpec& sp : projs) {
      const std::string base = p + sp.suffix;
      specs.push_back({base + ".q_weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
      specs.push_back({base + ".w_scale", "F16", {sp.rows, sp.cols / opts.group_size},
                       std::uint64_t(sp.rows) * (sp.cols / opts.group_size) * sizeof(__half)});
      if (opts.rank > 0) {
        specs.push_back({base + ".lora_up", "BF16", {sp.rows, opts.rank},
                         std::uint64_t(sp.rows) * opts.rank * sizeof(__nv_bfloat16)});
        specs.push_back({base + ".lora_down", "BF16", {opts.rank, sp.cols},
                         std::uint64_t(opts.rank) * sp.cols * sizeof(__nv_bfloat16)});
      }
      if (has_smooth) {
        specs.push_back(
            {base + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * sizeof(__nv_bfloat16)});
      }
    }
  }

  std::vector<std::pair<std::string, std::string>> meta = {
      {"format", "tela_qwen3vl_w4a8_v1"},
      {"group_size", std::to_string(opts.group_size)},
      {"rank", std::to_string(opts.rank)},
      {"hadamard", "walsh"},
      {"smooth", has_smooth ? "true" : "false"},
      {"smooth_alpha", std::format("{:.3g}", opts.smooth_alpha)},
      {"embed_dtype", "I8"},
      {"vision_dtype", "BF16"},
      {"calibrator", use_hess ? "native_full_hessian_gptq"
                              : (has_smooth ? (opts.diag_gptq && opts.group_size == 256 ? "native_hsvd_diag_gptq"
                                                                                        : "native_hsvd_clip")
                                            : "native_data_free_clip")},
  };
  if (has_smooth) meta.emplace_back("act_scales", act_path.filename().string());
  if (const auto it = file.metadata().find("minimax_h3_te"); it != file.metadata().end())
    meta.emplace_back("minimax_h3_te", it->second);

  SafetensorsStreamWriter writer(out_path, specs, meta);
  for (const std::string& name : visual_names) write_host_view(writer, file, name);
  write_embed_i8(file, cfg, embed_meta, writer, false);
  if (cfg.has_final_norm) write_host_view(writer, file, lm + "norm.weight");

  const int max_rows = std::max(2 * cfg.ffn, cfg.qkv_rows());
  const int max_cols = std::max({cfg.ffn, cfg.q_dim(), cfg.hidden});
  std::size_t max_out_bytes = 0;
  for (const FusedProjSpec& sp : projs)
    max_out_bytes = std::max(max_out_bytes, linear::int4::weight_bytes(sp.rows, sp.cols, opts.rank, opts.group_size));

  linear::int4::CalibrateOptions cal_opts{
      .rank = opts.rank, .boundary_rank = opts.rank, .boundary_blocks = 0, .group_size = opts.group_size,
      .gamma = has_smooth ? opts.gamma : 0.0f, .iters = opts.iters, .damping = opts.damping,
      .clip_w = opts.clip_w, .diag_gptq = opts.diag_gptq, .alpha = opts.smooth_alpha,
  };
  linear::int4::Calibrator calibrator(max_rows, max_cols, opts.rank, cal_opts);

  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng_small;
  int max_hess_k = 0;
  for (const auto& [name, entry] : hess_entries)
    if (entry.dim <= cfg.q_dim()) max_hess_k = std::max(max_hess_k, entry.dim);
  if (use_hess && max_hess_k > 0)
    hess_eng_small = std::make_unique<linear::hessian_gptq::Engine>(max_rows, max_hess_k, std::max(opts.rank, 8));

  Arena scratch;
  float *d_w_fp32 = nullptr, *d_i8_scale = nullptr, *d_tri_f32 = nullptr;
  std::uint8_t* d_stage = nullptr;
  __nv_bfloat16* d_x_rms = nullptr;
  std::byte* d_out = nullptr;
  double* d_h_f64 = nullptr;
  carve_arena(scratch, [&](Bump& b) {
    d_w_fp32 = b.alloc<float>(std::size_t(max_rows) * cfg.hidden);
    d_stage = b.alloc<std::uint8_t>(std::size_t(cfg.ffn) * cfg.hidden * sizeof(__nv_bfloat16));
    d_i8_scale = b.alloc<float>(std::size_t(max_rows));
    d_x_rms = b.alloc<__nv_bfloat16>(std::size_t(max_cols));
    d_out = b.alloc<std::byte>(max_out_bytes);
    if (use_hess && max_hess_k > 0) {
      d_tri_f32 = b.alloc<float>(model::hessian::upper_tri_elems(max_hess_k));
      d_h_f64 = b.alloc<double>(std::size_t(max_hess_k) * max_hess_k);
    }
  });

  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = lm + "layers." + std::to_string(layer) + ".";
    for (const char* norm_name : norm_sufs) write_host_view(writer, file, p + norm_name);

    for (int pi = 0; pi < 4; ++pi) {
      const FusedProjSpec& sp = projs[std::size_t(pi)];
      const std::string base = p + sp.suffix;
      dequant_fused_proj(file, cfg, p, pi, d_stage, d_i8_scale, d_w_fp32, stream, false);

      const __nv_bfloat16* x_rms_ptr = nullptr;
      if (has_smooth) {
        const TensorView& av = expect_tensor(*act_file, base, Dtype::bf16, {sp.cols});
        CUDA_CHECK(cudaMemcpyAsync(d_x_rms, av.data, av.bytes, cudaMemcpyHostToDevice, stream));
        x_rms_ptr = d_x_rms;
      }

      const auto hit = hess_entries.find(base);
      if (hit != hess_entries.end() && hess_eng_small && has_smooth && sp.cols <= max_hess_k) {
        const std::vector<float> tri = model::hessian::load_upper_tri(opts.hessians_dir, hit->second);
        CUDA_CHECK(cudaMemcpyAsync(d_tri_f32, tri.data(), tri.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        model::hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.cols, stream);
        const linear::hessian_gptq::Int4Config hcfg{
            .rank = opts.rank, .group_size = opts.group_size, .outer_iters = opts.iters,
            .damping = opts.damping, .smooth_alpha = opts.smooth_alpha, .compute_baseline = false,
        };
        const auto res =
            hess_eng_small->calibrate_int4_layer(d_w_fp32, x_rms_ptr, d_h_f64, sp.rows, sp.cols, hcfg, stream);
        writer.write_host(res.q_weight.data(), res.q_weight.size());
        writer.write_host(res.w_scale.data(), res.w_scale.size() * sizeof(__half));
        if (opts.rank > 0) {
          writer.write_host(res.lora_up.data(), res.lora_up.size() * sizeof(__nv_bfloat16));
          writer.write_host(res.lora_down.data(), res.lora_down.size() * sizeof(__nv_bfloat16));
        }
        writer.write_host(res.smooth_scale.data(), res.smooth_scale.size() * sizeof(__nv_bfloat16));
      } else {
        linear::Weight out_w = linear::int4::place_weight(d_out, sp.rows, sp.cols, opts.rank, opts.group_size);
        if (!has_smooth) out_w.smooth_scale = nullptr;
        const auto raw =
            calibrator.calibrate_layer(d_w_fp32, x_rms_ptr, sp.rows, sp.cols, layer * 4 + pi, out_w, stream);
        writer.write_dev(raw.q_weight, std::size_t(sp.rows) * (sp.cols / 2), stream);
        writer.write_dev(raw.w_scale_nk, std::size_t(sp.rows) * (sp.cols / opts.group_size) * sizeof(__half), stream);
        if (opts.rank > 0) {
          writer.write_dev(raw.lora_up, std::size_t(sp.rows) * opts.rank * sizeof(__nv_bfloat16), stream);
          writer.write_dev(raw.lora_down_raw, std::size_t(opts.rank) * sp.cols * sizeof(__nv_bfloat16), stream);
        }
        if (has_smooth) writer.write_dev(raw.smooth_scale, std::size_t(sp.cols) * sizeof(__nv_bfloat16), stream);
      }
    }
    log_export_progress("text_w4a8", layer, cfg.layers, t0);
  }

  gpu::sync_setup(stream);
  writer.finish();
  release_checkpoint_pages(file);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_w4a8", std::format("exported ({:.2f} GB · g={} · r={} · smooth={} · hess={} · {:.2f} s · {})",
                               double(fs::file_size(out_path)) / 1e9, opts.group_size, opts.rank,
                               has_smooth ? "on" : "off", use_hess ? "on" : "off", sec, out_path.string()));
}

Host load_nvfp4(const Safetensors& checkpoint, const Config& cfg, WeightPrecision precision, bool load_vision,
                bool allow_pin, const fs::path& spill_dir) {
  if (!is_nvfp4_precision(precision))
    throw std::invalid_argument("load_nvfp4: expected WeightPrecision::nvfp4 or nvfp4a8");
  if (!is_nvfp4_checkpoint(checkpoint)) {
    throw std::runtime_error(checkpoint.path().string() +
                             ": checkpoint is not NVFP4 Qwen3-VL; export via `tela quantize --format nvfp4`");
  }
  if (detail::is_comfy_nvfp4_checkpoint(checkpoint))
    return load_comfy_nvfp4(checkpoint, cfg, precision, load_vision, allow_pin, spill_dir);
  const auto t0 = std::chrono::steady_clock::now();
  const int hadamard = quant::detail::parse_nvfp4_hadamard(checkpoint, checkpoint.path());
  std::vector<Nvfp4ScaleJob> scale_jobs;
  AllocatedHost alloc = load_host_layers(
      checkpoint, cfg, precision, pick_vision_pieces(cfg, load_vision, true), "text_nvfp4_load", allow_pin,
      [&](Placer& p, int slot) { walk_layer_nvfp4(p, slot, "", cfg, hadamard, true, false); },
      [&](Placer& p, int slot, const std::string& pref, bool pinned) {
        walk_layer_nvfp4(p, slot, pref, cfg, hadamard, pinned, false, pinned ? &scale_jobs : nullptr);
      },
      [&] {
        run_parallel(k_pack_threads, scale_jobs.size(), [&](std::size_t i) { pack_nvfp4_scales_cpu(scale_jobs[i]); });
      },
      true);
  alloc.host.nvfp4_hadamard = hadamard;
  alloc.host.nvfp4_scales_packed = alloc.host.is_pinned();
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_nvfp4", std::format("host={} gb={:.2f} slot_mb={:.1f} hadamard={} pieces={} load_s={:.2f}",
                                alloc.host.is_pinned() ? "pinned" : "mmap", double(alloc.total) / 1e9,
                                double(alloc.host.pieces.slot_bytes) / 1048576.0,
                                hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                                alloc.host.pieces.copies.size(), sec));
  return std::move(alloc.host);
}

void export_nvfp4(const fs::path& checkpoint, const fs::path& out_path, cudaStream_t stream, int hadamard,
                  bool search_4over6) {
  if (hadamard != 0 && hadamard != linear::nvfp4::k_block_elems)
    throw std::invalid_argument("text_encoder::export_nvfp4: hadamard must be 0 or 16");
  const auto t0 = std::chrono::steady_clock::now();
  const Safetensors src = open_export_source(checkpoint);

  const Config cfg = Config::load(src);
  const std::string lm(cfg.lm_root()), vis(cfg.visual_root());
  const auto projs = fused_projs(cfg);
  const auto norm_sufs = lm_norm_suffixes(cfg);

  const detail::EmbedMeta embed_meta = detail::read_embed_meta(src);
  const std::vector<std::string> visual_names = collect_visual_names(src, vis);

  std::vector<TensorSpec> specs;
  specs.reserve(3 + visual_names.size() + std::size_t(cfg.layers) * (norm_sufs.size() + 12));
  append_embed_specs(specs, lm, embed_meta.vocab_rows, cfg.hidden);
  if (cfg.has_final_norm) push_view_spec(specs, src, lm + "norm.weight");
  for (const std::string& name : visual_names) push_view_spec(specs, src, name);
  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = lm + "layers." + std::to_string(layer) + ".";
    for (const char* suf : norm_sufs) push_view_spec(specs, src, p + suf);
    for (const FusedProjSpec& pr : projs) {
      const std::string base = p + pr.suffix;
      specs.push_back({base + ".weight", "U8", {pr.rows, pr.cols / 2}, std::uint64_t(pr.rows) * (pr.cols / 2)});
      specs.push_back({base + ".weight_scale", "F8_E4M3", {pr.rows, pr.cols / linear::nvfp4::k_block_elems},
                       std::uint64_t(pr.rows) * (pr.cols / linear::nvfp4::k_block_elems)});
      specs.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
    }
  }

  std::vector<std::pair<std::string, std::string>> meta = {
      {"format", "nvfp4"}, {"self_contained", "true"}, {"model_family", "qwen3vl"},
      {"block_size", std::to_string(linear::nvfp4::k_block_elems)}, {"scale_dtype", "F8_E4M3"},
      {"hadamard", hadamard == linear::nvfp4::k_block_elems ? "16" : "none"},
      {"weight_scale_search", search_4over6 ? "4over6" : "absmax"},
      {"embed_dtype", "I8"}, {"vision_dtype", "BF16"},
  };
  if (const auto it = src.metadata().find("minimax_h3_te"); it != src.metadata().end())
    meta.emplace_back("minimax_h3_te", it->second);

  SafetensorsStreamWriter writer(out_path, specs, meta);
  write_embed_i8(src, cfg, embed_meta, writer, true);
  if (cfg.has_final_norm) write_host_view(writer, src, lm + "norm.weight");
  for (const std::string& name : visual_names) write_host_view(writer, src, name, true);

  const int max_rows = std::max(2 * cfg.ffn, cfg.qkv_rows());
  float *d_f32 = nullptr, *d_scale = nullptr;
  std::uint8_t *d_stage = nullptr, *d_nvfp4 = nullptr, *d_scales_lin = nullptr;
  Arena scratch;
  carve_arena(scratch, [&](Bump& b) {
    d_f32 = b.alloc<float>(std::size_t(max_rows) * cfg.hidden);
    d_stage = b.alloc<std::uint8_t>(std::size_t(cfg.ffn) * cfg.hidden * sizeof(__nv_bfloat16));
    d_scale = b.alloc<float>(std::size_t(max_rows));
    d_nvfp4 = b.alloc<std::uint8_t>(linear::nvfp4::weight_bytes(max_rows, cfg.hidden));
    d_scales_lin = b.alloc<std::uint8_t>(std::size_t(max_rows) * (cfg.hidden / linear::nvfp4::k_block_elems));
  });

  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = lm + "layers." + std::to_string(layer) + ".";
    for (const char* suf : norm_sufs) write_host_view(writer, src, p + suf);
    for (int pi = 0; pi < 4; ++pi) {
      const FusedProjSpec& sp = projs[std::size_t(pi)];
      dequant_fused_proj(src, cfg, p, pi, d_stage, d_scale, d_f32, stream, true);
      const linear::Weight out_w = linear::nvfp4::place_weight(d_nvfp4, sp.rows, sp.cols, hadamard, false);
      linear::nvfp4::quantize_weight(d_f32, out_w, stream, search_4over6);
      linear::nvfp4::unpack_weight_scales(out_w.block_scale, d_scales_lin, sp.rows, sp.cols, stream);
      writer.write_dev(out_w.codes, std::size_t(sp.rows) * (sp.cols / 2), stream);
      writer.write_dev(d_scales_lin, std::size_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems), stream);
      writer.write_dev(out_w.scale, sizeof(float), stream);
    }
    log_export_progress("text_nvfp4", layer, cfg.layers, t0);
  }

  gpu::sync_setup(stream);
  writer.finish();
  release_checkpoint_pages(src);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_nvfp4", std::format("exported self-contained ({:.2f} GB · hadamard={} · search={} · {:.2f} s · {})",
                                double(fs::file_size(out_path)) / 1e9,
                                hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                                search_4over6 ? "4over6" : "absmax", sec, out_path.string()));
}

}
