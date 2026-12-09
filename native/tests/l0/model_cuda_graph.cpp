#include "check.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "models/h3/config.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/sha256.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "models/h3/layout.h"
#include "models/h3/ref_lora.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"
#include "plan/plan.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace h3;
using namespace h3::model;

namespace {

constexpr int k_inner = heads * head_dim;
constexpr int k_adaln_rows = modalities * 6 * hidden;

struct Stream {
  cudaStream_t handle = nullptr;
  Stream() { CUDA_CHECK(cudaStreamCreate(&handle)); }
  ~Stream() {
    if (handle) cudaStreamDestroy(handle);
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

std::string result_sha256(const Result& r) {
  std::vector<float> joined;
  joined.reserve(r.video.size() + r.audio.size());
  joined.insert(joined.end(), r.video.begin(), r.video.end());
  joined.insert(joined.end(), r.audio.begin(), r.audio.end());
  return Sha256::hex_of(joined.data(), joined.size() * sizeof(float));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  check::require(a.size() == b.size(), "size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    check::require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output value");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

float det_val(std::uint32_t& s, float scale) {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
void upload_vec(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

linear::Weight make_linear_weight(Bump& bump, linear::Format fmt, int rows, int cols, std::uint32_t seed,
                                  cudaStream_t stream) {
  std::uint32_t s = seed;
  if (fmt == linear::Format::int4) {
    constexpr int rank = linear::int4::default_rank;
    constexpr int grp = linear::int4::default_group_size;
    const std::size_t bytes = linear::int4::weight_bytes(rows, cols, rank, grp);
    void* mem = bump.alloc<std::byte>(bytes, 256);
    linear::Weight w = linear::int4::place_weight(mem, rows, cols, rank, grp);
    std::vector<std::uint8_t> codes(std::size_t(rows) * (cols / 2));
    for (std::uint8_t& c : codes) {
      s = s * 1664525u + 1013904223u;
      const std::uint8_t lo = static_cast<std::uint8_t>(6u + ((s >> 20) & 3u));
      const std::uint8_t hi = static_cast<std::uint8_t>(6u + ((s >> 24) & 3u));
      c = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    upload_vec(static_cast<std::uint8_t*>(w.codes), codes, stream);

    std::vector<__nv_bfloat16> lu(std::size_t(rows) * rank);
    for (auto& v : lu) v = __float2bfloat16_rn(det_val(s, 0.002f));
    upload_vec(const_cast<__nv_bfloat16*>(w.lora_up), lu, stream);

    Arena tmp;
    const std::size_t ws_n = std::size_t(rows) * (cols / grp);
    const std::size_t ld_n = std::size_t(rank) * cols;
    const std::size_t sm_n = std::size_t(cols);
    Bump tm = Bump::measure();
    tm.alloc<__half>(ws_n, 256);
    tm.alloc<__nv_bfloat16>(ld_n, 256);
    tm.alloc<__nv_bfloat16>(sm_n, 256);
    tmp.resize(tm.bytes());
    Bump tb = Bump::over(tmp.at(0), tmp.capacity());
    auto* d_ws = tb.alloc<__half>(ws_n, 256);
    auto* d_ld = tb.alloc<__nv_bfloat16>(ld_n, 256);
    auto* d_sm = tb.alloc<__nv_bfloat16>(sm_n, 256);

    std::vector<__half> ws(ws_n, __float2half(0.003f));
    std::vector<__nv_bfloat16> ld(ld_n);
    for (auto& v : ld) v = __float2bfloat16_rn(det_val(s, 0.002f));
    std::vector<__nv_bfloat16> sm(sm_n, __float2bfloat16_rn(1.0f));
    upload_vec(d_ws, ws, stream);
    upload_vec(d_ld, ld, stream);
    upload_vec(d_sm, sm, stream);
    linear::int4::prepare_weight(d_ws, d_ld, d_sm, w, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return w;
  }

  const std::size_t scales = linear::weight_bytes(fmt, rows, 0);
  const std::size_t total = linear::weight_bytes(fmt, rows, cols);
  const std::size_t code_bytes = total - scales;
  auto* mem = bump.alloc<std::byte>(total, 256);
  linear::Weight w{.codes = mem,
                   .scale = scales ? reinterpret_cast<float*>(mem + code_bytes) : nullptr,
                   .rows = rows,
                   .cols = cols};
  if (fmt == linear::Format::int8) {
    std::vector<std::int8_t> q(std::size_t(rows) * cols);
    for (std::int8_t& v : q) {
      s = s * 1664525u + 1013904223u;
      v = static_cast<std::int8_t>(int((s >> 24) % 7u) - 3);
    }
    std::vector<float> sc(std::size_t(rows), 0.0015f);
    upload_vec(static_cast<std::int8_t*>(w.codes), q, stream);
    upload_vec(w.scale, sc, stream);
  } else {
    std::vector<__nv_bfloat16> bf(std::size_t(rows) * cols);
    for (auto& v : bf) v = __float2bfloat16_rn(det_val(s, 0.003f));
    upload_vec(static_cast<__nv_bfloat16*>(w.codes), bf, stream);
  }
  return w;
}

struct SyntheticDit {
  Model model;
  Arena weight_arena;

  void build(const gpu::Facts& facts, linear::Format fmt, linear::Path lin_path, cudaStream_t stream) {
    gpu::Overrides ov;
    ov.weights = fmt;
    ov.linear = lin_path;
    model.profile = gpu::pick(facts, ov);
    model.resident_blocks = block_count;

    auto measure_weight = [](Bump& b, linear::Format f, int rows, int cols) {
      const std::size_t bytes = (f == linear::Format::int4)
                                    ? linear::int4::weight_bytes(rows, cols, linear::int4::default_rank,
                                                                 linear::int4::default_group_size)
                                    : linear::weight_bytes(f, rows, cols);
      b.alloc<std::byte>(bytes, 256);
    };

    Bump m = Bump::measure();
    measure_weight(m, fmt, 3 * k_inner, hidden);
    measure_weight(m, fmt, hidden, k_inner);
    measure_weight(m, fmt, 2 * ffn, hidden);
    measure_weight(m, fmt, hidden, ffn);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(head_dim, 256);
    m.alloc<__nv_bfloat16>(head_dim, 256);
    m.alloc<__nv_bfloat16>(std::size_t(k_adaln_rows) * curve_dim, 256);
    m.alloc<float>(k_adaln_rows, 256);

    measure_weight(m, linear::Format::bf16, 3 * k_inner, hidden);
    measure_weight(m, linear::Format::bf16, hidden, k_inner);
    measure_weight(m, linear::Format::bf16, 2 * ffn, hidden);
    measure_weight(m, linear::Format::bf16, hidden, ffn);
    measure_weight(m, linear::Format::bf16, hidden, text_dim);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);

    m.alloc<float>(std::size_t(curve_rows) * curve_dim, 256);
    m.alloc<float>(rope_freqs, 256);
    m.alloc<__nv_bfloat16>(std::size_t(hidden) * video_in, 256);
    m.alloc<float>(hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(hidden) * audio_in, 256);
    m.alloc<float>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(2 * hidden) * curve_dim, 256);
    m.alloc<float>(2 * hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(video_in) * hidden, 256);
    m.alloc<float>(video_in, 256);
    m.alloc<__nv_bfloat16>(std::size_t(audio_in) * hidden, 256);
    m.alloc<float>(audio_in, 256);

    weight_arena.resize(m.bytes());
    Bump b = Bump::over(weight_arena.at(0), weight_arena.capacity());
    std::uint32_t s = 12345u;

    auto alloc_bf16 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const __nv_bfloat16* {
      auto* p = b.alloc<__nv_bfloat16>(n, 256);
      std::vector<__nv_bfloat16> h(n);
      for (auto& v : h) v = __float2bfloat16_rn(bias_val + det_val(s, val_scale));
      upload_vec(p, h, stream);
      return p;
    };
    auto alloc_f32 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const float* {
      auto* p = b.alloc<float>(n, 256);
      std::vector<float> h(n);
      for (float& v : h) v = bias_val + det_val(s, val_scale);
      upload_vec(p, h, stream);
      return p;
    };

    Block shared{};
    shared.qkv = make_linear_weight(b, fmt, 3 * k_inner, hidden, 101u, stream);
    shared.out = make_linear_weight(b, fmt, hidden, k_inner, 202u, stream);
    shared.fc1 = make_linear_weight(b, fmt, 2 * ffn, hidden, 303u, stream);
    shared.fc2 = make_linear_weight(b, fmt, hidden, ffn, 404u, stream);
    shared.norm1 = alloc_bf16(hidden, 0.05f, 1.0f);
    shared.norm2 = alloc_bf16(hidden, 0.05f, 1.0f);
    shared.q_norm = alloc_bf16(head_dim, 0.05f, 1.0f);
    shared.k_norm = alloc_bf16(head_dim, 0.05f, 1.0f);
    shared.adaln = alloc_bf16(std::size_t(k_adaln_rows) * curve_dim, 0.01f);
    shared.adaln_bias = alloc_f32(k_adaln_rows, 0.01f);
    shared.base_adaln = shared.adaln;
    shared.base_adaln_bias = shared.adaln_bias;
    for (int i = 0; i < block_count; ++i) model.weights.blocks[i] = shared;

    RefinerBlock rblk{};
    rblk.qkv = make_linear_weight(b, linear::Format::bf16, 3 * k_inner, hidden, 505u, stream);
    rblk.out = make_linear_weight(b, linear::Format::bf16, hidden, k_inner, 606u, stream);
    rblk.fc1 = make_linear_weight(b, linear::Format::bf16, 2 * ffn, hidden, 707u, stream);
    rblk.fc2 = make_linear_weight(b, linear::Format::bf16, hidden, ffn, 808u, stream);
    rblk.norm1 = shared.norm1;
    rblk.norm2 = shared.norm2;
    rblk.q_norm = shared.q_norm;
    rblk.k_norm = shared.k_norm;
    for (int i = 0; i < refiner_block_count; ++i) model.weights.refiner[i] = rblk;

    Weights& w = model.weights;
    w.condition = make_linear_weight(b, linear::Format::bf16, hidden, text_dim, 909u, stream);
    w.condition.bias = alloc_bf16(hidden, 0.01f);
    w.refiner_norm = alloc_bf16(hidden, 0.05f, 1.0f);
    w.curve_table = alloc_f32(std::size_t(curve_rows) * curve_dim, 0.25f);
    {
      auto* p = b.alloc<float>(rope_freqs, 256);
      std::vector<float> inv(rope_freqs);
      for (int i = 0; i < rope_freqs; ++i) inv[i] = 1.0f / std::pow(10000.0f, float(i) / float(rope_freqs));
      upload_vec(p, inv, stream);
      w.inv_freq = p;
    }
    w.has_audio = true;
    w.head.kind = HeadKind::plain;
    w.head.pdd_steps = 1;
    w.io.video_patch = alloc_bf16(std::size_t(hidden) * video_in, 0.01f);
    w.io.video_patch_bias = alloc_f32(hidden, 0.01f);
    w.io.audio_patch = alloc_bf16(std::size_t(hidden) * audio_in, 0.01f);
    w.io.audio_patch_bias = alloc_f32(hidden, 0.01f);
    w.head_norm = alloc_bf16(hidden, 0.05f, 1.0f);
    w.io.head_adaln = alloc_bf16(std::size_t(2 * hidden) * curve_dim, 0.01f);
    w.io.head_adaln_bias = alloc_f32(2 * hidden, 0.01f);
    w.base_io = w.io;
    w.head.video_w = alloc_bf16(std::size_t(video_in) * hidden, 0.01f);
    w.head.video_b = alloc_f32(video_in, 0.01f);
    w.head.audio_w = alloc_bf16(std::size_t(audio_in) * hidden, 0.01f);
    w.head.audio_b = alloc_f32(audio_in, 0.01f);
    w.head.base_video_w = w.head.video_w;
    w.head.base_video_b = w.head.video_b;
    w.head.base_audio_w = w.head.audio_w;
    w.head.base_audio_b = w.head.audio_b;
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
};

layout::Layout make_layout(int text_rows, int video_t, int video_h, int video_w, int audio_t, int ref_rows = 0) {
  const int v_rows = video_t * (video_h / 2) * (video_w / 2);
  const int a_rows = audio_t * audio_streams;
  std::vector<layout::Segment> segs;
  int row = 0;
  segs.push_back({row, row + text_rows, layout::Kind::text});
  row += text_rows;
  if (ref_rows > 0) {
    segs.push_back({row, row + ref_rows, layout::Kind::ref_img, 1, 1, ref_rows});
    row += ref_rows;
  }
  if (a_rows > 0) {
    segs.push_back({row, row + a_rows, layout::Kind::audio});
    row += a_rows;
  }
  segs.push_back({row, row + v_rows, layout::Kind::video, video_t, video_h / 2, video_w / 2});
  row += v_rows;
  std::vector<double> pos(std::size_t(row) * 3, 0.0);
  for (int i = 0; i < row; ++i) {
    pos[std::size_t(i) * 3 + 0] = double(i % 7);
    pos[std::size_t(i) * 3 + 1] = double((i / 7) % 11);
    pos[std::size_t(i) * 3 + 2] = double(i / 77);
  }
  std::vector<std::uint8_t> tags(std::size_t(text_rows), 1);
  return layout::regroup(segs, pos, tags);
}

Request make_request(int text_rows, int video_t, int video_h, int video_w, int audio_t, std::vector<float> sigmas,
                     float cfg_scale = 0.f, int uncond_text_rows = 0, int ref_rows = 0) {
  Request req;
  req.layout = make_layout(text_rows, video_t, video_h, video_w, audio_t, ref_rows);
  std::uint32_t s = 77777u;
  req.text.resize(std::size_t(text_rows) * text_dim);
  for (auto& v : req.text) v = __float2bfloat16_rn(det_val(s, 0.2f));
  req.video_t = video_t;
  req.video_h = video_h;
  req.video_w = video_w;
  req.audio_t = audio_t;
  req.audio_scale = 1.f;
  req.shift_video = 3.f;
  req.shift_audio = 1.f;
  req.sampler = Sampler::euler;
  req.sigmas = std::move(sigmas);
  const std::size_t vf = std::size_t(latent_channels) * video_t * video_h * video_w;
  const std::size_t af = std::size_t(audio_in) * audio_streams * audio_t;
  req.video.resize(vf);
  req.noise_video.resize(vf);
  req.clean_video.resize(vf, 0.f);
  for (std::size_t i = 0; i < vf; ++i) {
    req.video[i] = det_val(s, 0.5f);
    req.noise_video[i] = req.video[i];
  }
  req.audio.resize(af);
  req.noise_audio.resize(af);
  req.clean_audio.resize(af, 0.f);
  for (std::size_t i = 0; i < af; ++i) {
    req.audio[i] = det_val(s, 0.5f);
    req.noise_audio[i] = req.audio[i];
  }
  if (ref_rows > 0) {
    req.cond_video.resize(std::size_t(ref_rows) * video_in);
    for (float& v : req.cond_video) v = det_val(s, 0.2f);
  }
  if (cfg_scale > 1.0f) {
    const int ut = uncond_text_rows > 0 ? uncond_text_rows : text_rows;
    req.cfg_scale = cfg_scale;
    req.layout_uncond = make_layout(ut, video_t, video_h, video_w, audio_t, ref_rows);
    req.text_uncond.resize(std::size_t(ut) * text_dim);
    for (auto& v : req.text_uncond) v = __float2bfloat16_rn(det_val(s, 0.2f));
  }
  return req;
}

struct HudProbe {
  struct Box {
    HudProbe* owner = nullptr;
    std::atomic<bool> freed{false};
  };
  std::atomic<int> block_cb_count{0};
  std::atomic<int> step_cb_count{0};
  std::atomic<int> double_free_detected{0};

  static void CUDART_CB trampoline(void* user) {
    auto* box = static_cast<Box*>(user);
    if (box->freed.exchange(true)) {
      box->owner->double_free_detected.fetch_add(1);
      return;
    }
    box->owner->block_cb_count.fetch_add(1);
    delete box;
  }

  static void on_block(void* ctx, int, int, int, int, cudaStream_t stream) {
    auto* self = static_cast<HudProbe*>(ctx);
    auto* box = new Box{self, false};
    CUDA_CHECK(cudaLaunchHostFunc(stream, trampoline, box));
  }

  static void on_step_x0(void* ctx, int, int, const float*, bool, int, int, int, double, cudaStream_t) {
    static_cast<HudProbe*>(ctx)->step_cb_count.fetch_add(1);
  }
};

std::filesystem::path write_dummy_ref_lora() {
  const std::filesystem::path path = check::scratch("cuda_graph_ref_lora.safetensors");
  constexpr int rank = 4;
  std::vector<__nv_bfloat16> a(std::size_t(rank) * hidden, __float2bfloat16_rn(0.001f));
  std::vector<__nv_bfloat16> b(std::size_t(k_inner) * rank, __float2bfloat16_rn(0.001f));
  const std::size_t a_bytes = a.size() * sizeof(__nv_bfloat16);
  const std::size_t b_bytes = b.size() * sizeof(__nv_bfloat16);
  const std::string header =
      "{\"transformer_blocks.0.attn.to_q.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(rank) +
      "," + std::to_string(hidden) + "],\"data_offsets\":[0," + std::to_string(a_bytes) +
      "]},\"transformer_blocks.0.attn.to_q.lora_B.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(k_inner) +
      "," + std::to_string(rank) + "],\"data_offsets\":[" + std::to_string(a_bytes) + "," +
      std::to_string(a_bytes + b_bytes) + "]}}";
  std::ofstream out(path, std::ios::binary);
  check::require(bool(out), "cannot write dummy ref lora");
  const std::uint64_t hlen = header.size();
  out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  out.write(header.data(), std::streamsize(header.size()));
  out.write(reinterpret_cast<const char*>(a.data()), std::streamsize(a_bytes));
  out.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b_bytes));
  out.close();
  return path;
}

void verify_precision_parity(const gpu::Facts& facts, const char* label, linear::Format fmt, linear::Path lin_path,
                             cudaStream_t stream) {
  SyntheticDit dit;
  dit.build(facts, fmt, lin_path, stream);

  const std::vector<float> sigmas = {1.0f, 0.75f, 0.50f, 0.25f, 0.0f};
  const Request req_cfg1 = make_request(16, 1, 8, 8, 8, sigmas);

  plan::Settings eager_attn;
  eager_attn.cuda_graph = plan::CudaGraph::off;
  plan::Settings graph_attn;
  graph_attn.cuda_graph = plan::CudaGraph::on;

  perf::state().reset();
  prepare(dit.model, req_cfg1, eager_attn, 0, stream);
  const Result ref = render(dit.model, req_cfg1, eager_attn, stream);
  check::require(perf::state().cuda_graph_summary() == "OFF(disabled)",
                 std::string(label) + ": eager must report OFF(disabled), got " + perf::state().cuda_graph_summary());
  const std::string ref_sha = result_sha256(ref);

  HudProbe hud;
  Progress prog{.ctx = &hud, .on_block = HudProbe::on_block, .on_step_x0 = HudProbe::on_step_x0};
  dit.model.progress = &prog;
  perf::state().reset();
  prepare(dit.model, req_cfg1, graph_attn, 0, stream);
  const Result cold = render(dit.model, req_cfg1, graph_attn, stream);
  dit.model.progress = nullptr;

  check::require(hud.double_free_detected.load() == 0, std::string(label) + ": PreviewHud UAF/double-free detected");
  check::require(hud.block_cb_count.load() == 10,
                 std::string(label) + ": expected 10 on_block callbacks on cold step 0 only, got " +
                     std::to_string(hud.block_cb_count.load()));
  check::require(hud.step_cb_count.load() == 4, std::string(label) + ": on_step_x0 must fire on all 4 steps");
  check::require(perf::state().cuda_graph.captures == 1 && perf::state().cuda_graph.replays == 3,
                 std::string(label) + ": expected 1 capture & 3 replays on cold 4-step render, got " +
                     perf::state().cuda_graph_summary());
  check::require(max_abs_diff(cold.video, ref.video) == 0.0 && max_abs_diff(cold.audio, ref.audio) == 0.0,
                 std::string(label) + ": cold graph diverged from eager");
  check::require(result_sha256(cold) == ref_sha, std::string(label) + ": cold graph SHA-256 mismatch");

  HudProbe hud_warm;
  Progress prog_warm{.ctx = &hud_warm, .on_block = HudProbe::on_block, .on_step_x0 = nullptr};
  dit.model.progress = &prog_warm;
  perf::state().reset();
  prepare(dit.model, req_cfg1, graph_attn, 0, stream);
  const Result warm = render(dit.model, req_cfg1, graph_attn, stream);
  dit.model.progress = nullptr;

  check::require(hud_warm.double_free_detected.load() == 0, std::string(label) + ": warm PreviewHud double-free");
  check::require(hud_warm.block_cb_count.load() == 0,
                 std::string(label) + ": warm replay must suppress all on_block callbacks");
  check::require(perf::state().cuda_graph.captures == 0 && perf::state().cuda_graph.replays == 4,
                 std::string(label) + ": warm repeat render must hit cache on step 0 (replays=4), got " +
                     perf::state().cuda_graph_summary());
  check::require(warm.step_ms.size() == 4, std::string(label) + ": deferred step_ms length mismatch");
  for (double ms : warm.step_ms) check::require(ms > 0.0, std::string(label) + ": non-positive deferred step_ms");
  check::require(max_abs_diff(warm.video, ref.video) == 0.0 && max_abs_diff(warm.audio, ref.audio) == 0.0,
                 std::string(label) + ": warm graph diverged from eager");
  check::require(result_sha256(warm) == ref_sha, std::string(label) + ": warm graph SHA-256 mismatch");
  check::require(perf::state().quant_norm.seen && perf::state().attn_gate.seen && perf::state().mlp_gate.seen,
                 std::string(label) + ": warm graph replay must preserve fusion telemetry");

  const Request req_cfg2 = make_request(16, 1, 8, 8, 8, sigmas, 2.5f, 12);
  perf::state().reset();
  prepare(dit.model, req_cfg2, eager_attn, 0, stream);
  const Result ref_cfg2 = render(dit.model, req_cfg2, eager_attn, stream);
  const std::string ref_cfg2_sha = result_sha256(ref_cfg2);

  for (int pass = 0; pass < 2; ++pass) {
    perf::state().reset();
    prepare(dit.model, req_cfg2, graph_attn, 0, stream);
    const Result got = render(dit.model, req_cfg2, graph_attn, stream);
    check::require(max_abs_diff(got.video, ref_cfg2.video) == 0.0 && max_abs_diff(got.audio, ref_cfg2.audio) == 0.0,
                   std::string(label) + ": CFG=2 pass " + std::to_string(pass) + " diverged from eager");
    check::require(result_sha256(got) == ref_cfg2_sha,
                   std::string(label) + ": CFG=2 pass " + std::to_string(pass) + " SHA-256 mismatch");
    check::require(perf::state().cuda_graph.replays >= 6,
                   std::string(label) + ": CFG=2 expected >=6 replays, got " + perf::state().cuda_graph_summary());
    if (dit.model.graph_cache) {
      for (const GraphEntry& e : dit.model.graph_cache->entries)
        check::require(e.key.cfg_branch == 0, std::string(label) + ": uncond cfg_branch=1 leaked past render");
    }
  }

  std::printf("parity %-5s  cfg1_sha=%s  cfg2_sha=%s  max_abs_diff=0.0  ok\n", label, ref_sha.substr(0, 12).c_str(),
              ref_cfg2_sha.substr(0, 12).c_str());
}

void verify_swiglu_quant_toggle(const gpu::Facts& facts, cudaStream_t stream) {
  if (!linear::swiglu_quant_supported(linear::Format::int8, linear::Path::base)) {
    std::printf("swiglu-quant toggle  skipped (requires sm_80+)\n");
    return;
  }
  SyntheticDit dit;
  dit.build(facts, linear::Format::int8, linear::Path::base, stream);
  const std::vector<float> sigmas = {1.0f, 0.75f, 0.50f, 0.25f, 0.0f};
  const Request req = make_request(16, 1, 8, 8, 8, sigmas);

  plan::Settings on_eager, off_eager;
  on_eager.cuda_graph = off_eager.cuda_graph = plan::CudaGraph::off;
  plan::set(off_eager, "swiglu-quant", "off", block_count);
  plan::Settings on_graph = on_eager, off_graph = off_eager;
  on_graph.cuda_graph = off_graph.cuda_graph = plan::CudaGraph::on;

  perf::state().reset();
  prepare(dit.model, req, on_eager, 0, stream);
  const Result on_ref = render(dit.model, req, on_eager, stream);
  check::require(perf::state().swiglu_quant.seen && !perf::state().swiglu_quant.off,
                 "swiglu-quant=on must run the fused SwiGLU-quant kernel on INT8");
  perf::state().reset();
  prepare(dit.model, req, off_eager, 0, stream);
  const Result off_ref = render(dit.model, req, off_eager, stream);
  const perf::Fusion& sq = perf::state().swiglu_quant;
  const char* sq_reason = sq.reason.load();
  check::require(sq.off && !sq.warn_off && sq_reason != nullptr && std::string(sq_reason) == "user",
                 "swiglu-quant=off must report swiglu_quant=OFF(user) without a fallback warning");
  check::require(result_sha256(on_ref) != result_sha256(off_ref),
                 "swiglu-quant=off must change INT8 numerics, otherwise the graph-key check below proves nothing");

  perf::state().reset();
  prepare(dit.model, req, on_graph, 0, stream);
  const Result on_got = render(dit.model, req, on_graph, stream);
  check::require(result_sha256(on_got) == result_sha256(on_ref), "swiglu-quant=on graph diverged from eager");
  for (int pass = 0; pass < 2; ++pass) {
    perf::state().reset();
    prepare(dit.model, req, off_graph, 0, stream);
    const Result off_got = render(dit.model, req, off_graph, stream);
    check::require(max_abs_diff(off_got.video, off_ref.video) == 0.0 && max_abs_diff(off_got.audio, off_ref.audio) == 0.0 &&
                       result_sha256(off_got) == result_sha256(off_ref),
                   "swiglu-quant=off graph pass " + std::to_string(pass) + " replayed a swiglu-quant=on graph");
    check::require(pass == 1 || perf::state().cuda_graph.captures >= 1,
                   "swiglu-quant=off must capture its own graph, got " + perf::state().cuda_graph_summary());
  }
  std::printf("swiglu-quant toggle  on_sha=%s  off_sha=%s  graph==eager  ok\n",
              result_sha256(on_ref).substr(0, 12).c_str(), result_sha256(off_ref).substr(0, 12).c_str());
}

void verify_qkv_chunk_and_gates(const gpu::Facts& facts, cudaStream_t stream) {
  SyntheticDit dit;
  dit.build(facts, linear::Format::int8, linear::Path::base, stream);
  const std::vector<float> sigmas = {1.0f, 0.75f, 0.50f, 0.25f, 0.0f};
  const Request req = make_request(16, 1, 16, 16, 8, sigmas);

  plan::Settings qkv_eager, qkv_graph;
  plan::set(qkv_eager, "qkv-chunk", "64", block_count);
  qkv_eager.cuda_graph = plan::CudaGraph::off;
  qkv_graph = qkv_eager;
  qkv_graph.cuda_graph = plan::CudaGraph::on;

  prepare(dit.model, req, qkv_eager, 0, stream);
  const Result ref = render(dit.model, req, qkv_eager, stream);
  const std::string ref_sha = result_sha256(ref);

  for (int pass = 0; pass < 2; ++pass) {
    perf::state().reset();
    prepare(dit.model, req, qkv_graph, 0, stream);
    const Result got = render(dit.model, req, qkv_graph, stream);
    check::require(max_abs_diff(got.video, ref.video) == 0.0 && max_abs_diff(got.audio, ref.audio) == 0.0,
                   "qkv_chunk graph diverged on pass " + std::to_string(pass));
    check::require(result_sha256(got) == ref_sha, "qkv_chunk graph SHA-256 mismatch");
    check::require(perf::state().cuda_graph.replays == 3,
                   "qkv_chunk must run step 0 eager for has_lagged=false and graph steps 1..3, got " +
                       perf::state().cuda_graph_summary());
  }

  plan::Settings auto_attn;
  auto_attn.cuda_graph = plan::CudaGraph::auto_;
  perf::state().reset();
  prepare(dit.model, req, auto_attn, 0, stream);
  const Result auto_res = render(dit.model, req, auto_attn, stream);
  check::require(perf::state().cuda_graph.replays >= 3,
                 "auto mode on <=16384 tokens must graph, got " + perf::state().cuda_graph_summary());
  {
    plan::Settings dense_eager;
    prepare(dit.model, req, dense_eager, 0, stream);
    const Result dense_ref = render(dit.model, req, dense_eager, stream);
    check::require(max_abs_diff(auto_res.video, dense_ref.video) == 0.0 &&
                       max_abs_diff(auto_res.audio, dense_ref.audio) == 0.0,
                   "auto mode diverged from eager");
  }

  {
    plan::Settings on_attn;
    on_attn.cuda_graph = plan::CudaGraph::on;
    perf::state().reset();
    prepare(dit.model, req, on_attn, 0, nullptr);
    (void)render(dit.model, req, on_attn, nullptr);
    check::require(perf::state().cuda_graph_summary() == "OFF(default_stream)",
                   "nullptr stream must report OFF(default_stream), got " + perf::state().cuda_graph_summary());
  }

  {
    const Request req1 = make_request(16, 1, 8, 8, 8, {1.0f, 0.0f});
    plan::Settings auto1;
    auto1.cuda_graph = plan::CudaGraph::auto_;
    dit.model.graph_cache.reset();
    perf::state().reset();
    prepare(dit.model, req1, auto1, 0, stream);
    (void)render(dit.model, req1, auto1, stream);
    check::require(perf::state().cuda_graph_summary() == "OFF(single_step)",
                   "1-step auto must report OFF(single_step), got " + perf::state().cuda_graph_summary());
  }

  {
    const Request ref_req = make_request(16, 1, 8, 8, 8, sigmas, 0.f, 0, 16);
    plan::Settings reuse_attn;
    plan::set(reuse_attn, "reuse", "on", block_count);
    reuse_attn.cuda_graph = plan::CudaGraph::on;
    dit.model.plan = plan::open(reuse_attn);
    perf::state().reset();
    prepare(dit.model, ref_req, reuse_attn, 0, stream);
    const Result r_graph = render(dit.model, ref_req, reuse_attn, stream);
    check::require(perf::state().cuda_graph_summary() == "OFF(reuse_cache)",
                   "ReuseCache must report OFF(reuse_cache), got " + perf::state().cuda_graph_summary());
    plan::close(dit.model.plan);
    reuse_attn.cuda_graph = plan::CudaGraph::off;
    dit.model.plan = plan::open(reuse_attn);
    prepare(dit.model, ref_req, reuse_attn, 0, stream);
    const Result r_eager = render(dit.model, ref_req, reuse_attn, stream);
    check::require(max_abs_diff(r_graph.video, r_eager.video) == 0.0, "ReuseCache gated path diverged");
    plan::close(dit.model.plan);
  }

  {
    const std::filesystem::path lora_path = write_dummy_ref_lora();
    const Request ref_req = make_request(16, 1, 8, 8, 8, sigmas, 0.f, 0, 16);
    dit.model.ref_lora = model::RefLora::open(lora_path, {block_count, hidden, ffn, heads, head_dim}, 1.0f);
    plan::Settings on_attn;
    on_attn.cuda_graph = plan::CudaGraph::on;
    perf::state().reset();
    prepare(dit.model, ref_req, on_attn, 0, stream);
    const Result r_graph = render(dit.model, ref_req, on_attn, stream);
    check::require(perf::state().cuda_graph_summary() == "OFF(ref_lora)",
                   "RefBranch must report OFF(ref_lora), got " + perf::state().cuda_graph_summary());
    on_attn.cuda_graph = plan::CudaGraph::off;
    prepare(dit.model, ref_req, on_attn, 0, stream);
    const Result r_eager = render(dit.model, ref_req, on_attn, stream);
    check::require(max_abs_diff(r_graph.video, r_eager.video) == 0.0, "RefBranch gated path diverged");
    dit.model.ref_lora.reset();
    std::error_code ec;
    std::filesystem::remove(lora_path, ec);
  }

  {
    plan::Settings on_attn;
    on_attn.cuda_graph = plan::CudaGraph::on;
    prepare(dit.model, req, on_attn, 0, stream);
    dit.model.resident_blocks = block_count - 1;
    const GraphGate g_stream = check_graph_gate(dit.model, req, 1, 4, on_attn, stream);
    check::require(!g_stream.eligible && std::strcmp(g_stream.reason, "streamed_blocks") == 0,
                   "streamed_blocks gate mismatch");
    dit.model.resident_blocks = block_count;

    Request spark_req;
    spark_req.layout = make_layout(16, 16, 32, 32, 8);
    plan::Settings spark_attn;
    plan::set(spark_attn, "spark", "on", block_count);
    plan::set(spark_attn, "spark-min-rows", "64", block_count);
    plan::set(spark_attn, "spark-warmup", "0", block_count);
    spark_attn.cuda_graph = plan::CudaGraph::on;
    const GraphGate g_spark = check_graph_gate(dit.model, spark_req, 1, 4, spark_attn, stream);
    check::require(!g_spark.eligible && std::strcmp(g_spark.reason, "spark_reblock") == 0,
                   std::string("spark_reblock gate mismatch: ") + (g_spark.reason ? g_spark.reason : "eligible"));

    Request big_req;
    big_req.layout.rows = k_auto_max_tokens + 1;
    plan::Settings auto_big;
    auto_big.cuda_graph = plan::CudaGraph::auto_;
    const GraphGate g_big = check_graph_gate(dit.model, big_req, 1, 4, auto_big, stream);
    check::require(!g_big.eligible && std::strcmp(g_big.reason, "tokens_above_auto") == 0,
                   "tokens_above_auto gate mismatch");
  }

  std::printf("gates & qkv_chunk ok (disabled, default_stream, single_step, reuse_cache, ref_lora, streamed_blocks, spark_reblock, tokens_above_auto)\n");
}

void verify_horizon_basis_graph_and_hotswap(const gpu::Facts& facts, cudaStream_t stream) {
  const check::ScratchDir tmp("graph_anyflow2");
  const auto write_af = [&](const std::filesystem::path& p, bool valid_audio) {
    constexpr int k_rank = 8, k_basis = 8;
    std::vector<__nv_bfloat16> qa(std::size_t(k_rank) * hidden, __float2bfloat16_rn(0.002f));
    std::vector<__nv_bfloat16> qb(std::size_t(k_inner) * k_rank, __float2bfloat16_rn(0.002f));
    std::vector<__nv_bfloat16> va(std::size_t(k_rank) * hidden, __float2bfloat16_rn(0.01f));
    std::vector<__nv_bfloat16> vb(std::size_t(k_basis) * video_in * k_rank, __float2bfloat16_rn(0.01f));
    std::vector<__nv_bfloat16> aa(std::size_t(k_rank) * hidden, __float2bfloat16_rn(0.01f));
    std::vector<__nv_bfloat16> ab(std::size_t(k_basis) * audio_in * k_rank, __float2bfloat16_rn(0.01f));
    std::vector<std::pair<std::string, TensorView>> views = {
        {"transformer_blocks.0.attn.to_q.lora_A.weight",
         {Dtype::bf16, {k_rank, hidden}, reinterpret_cast<const std::byte*>(qa.data()), qa.size() * 2, 0}},
        {"transformer_blocks.0.attn.to_q.lora_B.weight",
         {Dtype::bf16, {k_inner, k_rank}, reinterpret_cast<const std::byte*>(qb.data()), qb.size() * 2, 0}},
        {"proj_out.basis_proj.lora_A.weight",
         {Dtype::bf16, {k_rank, hidden}, reinterpret_cast<const std::byte*>(va.data()), va.size() * 2, 0}},
        {"proj_out.basis_proj.lora_B.weight",
         {Dtype::bf16, {k_basis * video_in, k_rank}, reinterpret_cast<const std::byte*>(vb.data()), vb.size() * 2, 0}},
    };
    if (valid_audio) {
      views.push_back({"audio_proj_out.basis_proj.lora_A.weight",
                       {Dtype::bf16, {k_rank, hidden}, reinterpret_cast<const std::byte*>(aa.data()), aa.size() * 2, 0}});
      views.push_back({"audio_proj_out.basis_proj.lora_B.weight",
                       {Dtype::bf16, {k_basis * audio_in, k_rank}, reinterpret_cast<const std::byte*>(ab.data()),
                        ab.size() * 2, 0}});
    }
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"horizon_basis", "triangular"}, {"horizon_final_step_scale", "0.6"}};
    write_safetensors(p, views, meta);
  };

  const std::filesystem::path ok_af = tmp.dir / "af2_ok.safetensors";
  const std::filesystem::path bad_af = tmp.dir / "af2_bad.safetensors";
  write_af(ok_af, true);
  write_af(bad_af, false);

  SyntheticDit dit;
  dit.build(facts, linear::Format::int8, linear::Path::base, stream);
  const auto lins = model::linears();
  const lora::Stack ok_stack =
      lora::open(std::array{lora::File{ok_af, 1.f, lora::Apply::branch}}, lins, model::lora_policy());
  attach_branches(dit.model, ok_stack, stream);
  check::require(dit.model.weights.head.kind == HeadKind::horizon_basis && !dit.model.weights.head.basis_in_main_heap,
                 "branch AnyFlow2 attached to branch_heap");

  const Request req4 = make_request(16, 1, 8, 8, 8, shifted_schedule(4, 12.f, 1.f, 0.6f));
  plan::Settings eager_attn, graph_attn;
  eager_attn.cuda_graph = plan::CudaGraph::off;
  graph_attn.cuda_graph = plan::CudaGraph::on;

  prepare(dit.model, req4, eager_attn, 0, stream);
  const Result r_eager = render(dit.model, req4, eager_attn, stream);
  perf::state().reset();
  prepare(dit.model, req4, graph_attn, 0, stream);
  const Result r_graph = render(dit.model, req4, graph_attn, stream);
  check::require(max_abs_diff(r_eager.video, r_graph.video) == 0.0 && max_abs_diff(r_eager.audio, r_graph.audio) == 0.0,
                 "horizon_basis CUDA Graph must be bit-exact vs eager");
  check::require(perf::state().cuda_graph.replays >= 3, "horizon_basis graph replayed");

  const Request req6 = make_request(16, 1, 8, 8, 8, shifted_schedule(6, 12.f, 1.f, 0.6f));
  perf::state().reset();
  prepare(dit.model, req6, graph_attn, 0, stream);
  const Result r6 = render(dit.model, req6, graph_attn, stream);
  check::require(perf::state().cuda_graph.replays >= 5, "6-step switch reuses graph");
  check::require(max_abs_diff(r_graph.video, r6.video) > 1e-5, "4-step vs 6-step outputs diverge");

  const lora::Stack bad_stack =
      lora::open(std::array{lora::File{bad_af, 1.f, lora::Apply::branch}}, lins, model::lora_policy());
  check::require(!check::error_of([&] { attach_branches(dit.model, bad_stack, stream); }).empty(),
                 "invalid branch AnyFlow2 throws before clearing");
  check::require(dit.model.weights.head.kind == HeadKind::horizon_basis && !dit.model.weights.branch_factors.empty(),
                 "failed branch attach preserves prior ready state");

  const lora::Stack empty_stack = lora::open(std::span<const lora::File>{}, lins, model::lora_policy());
  attach_branches(dit.model, empty_stack, stream);
  check::require(dit.model.weights.head.kind == HeadKind::plain && dit.model.weights.branch_factors.empty(),
                 "clearing branch LoRA restores HeadKind::plain");
  std::printf("horizon_basis graph & hotswap ok\n");
}

}

int main() {
  return test_gpu::run("model_cuda_graph", [] {
    const gpu::Facts facts = gpu::read(0);
    Stream stream;
    verify_precision_parity(facts, "int8", linear::Format::int8, linear::Path::base, stream.handle);
    verify_precision_parity(facts, "bf16", linear::Format::bf16, linear::Path::base, stream.handle);
    verify_qkv_chunk_and_gates(facts, stream.handle);
    verify_swiglu_quant_toggle(facts, stream.handle);
    verify_horizon_basis_graph_and_hotswap(facts, stream.handle);
    if (gpu::supported(linear::Format::int4, linear::Path::w4a8, facts))
      verify_precision_parity(facts, "w4a8", linear::Format::int4, linear::Path::w4a8, stream.handle);
  });
}
