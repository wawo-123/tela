#include "models/magi2/audio_vae.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "kernels/conv/conv1d.h"
#include "models/common/resample.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace h3::magi2 {

namespace {

constexpr std::size_t k_gemm_workspace_bytes = std::size_t(32) << 20;
constexpr std::size_t k_float_align = 16;
constexpr int k_halo = 32;
constexpr int k_chunk_core_steps = 64;
constexpr int k_chunk_halo_steps = 12;
constexpr int k_max_chunk_steps = k_chunk_core_steps + 2 * k_chunk_halo_steps;
constexpr int k_dilations[3] = {1, 3, 9};
constexpr float k_snake_eps = 1e-9f;

std::string oobleck_prefix(const Safetensors& st) {
  if (st.has("pretransform.model.decoder.layers.0.weight_v")) return "pretransform.model.decoder.";
  if (st.has("decoder.layers.0.weight_v")) return "decoder.";
  if (st.has("layers.0.weight_v")) return "";
  throw std::runtime_error("magi2::OobleckDecoder: missing Oobleck decoder layers.0.weight_v");
}

std::size_t reserve_floats(std::size_t& cursor, std::size_t count) noexcept {
  cursor = round_up(cursor, k_float_align);
  const std::size_t off = cursor;
  cursor += count;
  return off;
}

void measure_conv(OobleckDecoder::ConvSpec& spec, std::size_t& cursor, int in_ch, int out_ch, int taps, bool has_bias) {
  spec.in_ch = in_ch;
  spec.out_ch = out_ch;
  spec.taps = taps;
  spec.has_bias = has_bias;
  spec.weight = reserve_floats(cursor, std::size_t(taps) * std::size_t(out_ch) * std::size_t(in_ch));
  spec.bias = has_bias ? reserve_floats(cursor, static_cast<std::size_t>(out_ch)) : 0;
}

void measure_snake(OobleckDecoder::SnakeSpec& spec, std::size_t& cursor, int ch) {
  spec.ch = ch;
  spec.alpha = reserve_floats(cursor, static_cast<std::size_t>(ch));
  spec.inv_beta = reserve_floats(cursor, static_cast<std::size_t>(ch));
}

OobleckDecoder::Layout build_layout(const Safetensors& st, const std::string& prefix, bool final_tanh) {
  OobleckDecoder::Layout layout;
  layout.cfg = OobleckConfig::probe(st);
  layout.cfg.final_tanh = final_tanh;

  std::size_t cur = 0;
  const int n_blocks = static_cast<int>(layout.cfg.block_strides.size());
  const int stem_out = layout.cfg.block_in_ch.front();
  measure_conv(layout.stem, cur, layout.cfg.latent_dim, stem_out, 7, st.has(prefix + "layers.0.bias"));

  layout.blocks.resize(static_cast<std::size_t>(n_blocks));
  for (int b = 0; b < n_blocks; ++b) {
    auto& blk = layout.blocks[static_cast<std::size_t>(b)];
    const int in_ch = layout.cfg.block_in_ch[static_cast<std::size_t>(b)];
    const int out_ch = layout.cfg.block_out_ch[static_cast<std::size_t>(b)];
    const int stride = layout.cfg.block_strides[static_cast<std::size_t>(b)];
    const std::string bp = prefix + "layers." + std::to_string(b + 1) + ".";
    blk.stride = stride;
    measure_snake(blk.act, cur, in_ch);
    measure_conv(blk.up, cur, in_ch, out_ch, 2 * stride, st.has(bp + "layers.1.bias"));
    for (int u = 0; u < 3; ++u) {
      auto& unit = blk.units[u];
      const std::string up = bp + "layers." + std::to_string(2 + u) + ".";
      unit.dilation = k_dilations[u];
      measure_snake(unit.act1, cur, out_ch);
      measure_conv(unit.conv1, cur, out_ch, out_ch, 7, st.has(up + "layers.1.bias"));
      measure_snake(unit.act2, cur, out_ch);
      measure_conv(unit.conv2, cur, out_ch, out_ch, 1, st.has(up + "layers.3.bias"));
    }
  }

  const int final_in = layout.cfg.block_out_ch.back();
  const std::string fp = prefix + "layers." + std::to_string(n_blocks + 2) + ".";
  measure_snake(layout.final_act, cur, final_in);
  measure_conv(layout.final_conv, cur, final_in, layout.cfg.out_channels, 7, st.has(fp + "bias"));

  layout.weight_floats = round_up(cur, k_float_align);
  layout.weight_bytes = layout.weight_floats * sizeof(float);
  return layout;
}

void load_conv_weights(const Safetensors& st, const std::string& key_prefix, const OobleckDecoder::ConvSpec& spec,
                       bool transposed, float* host_buf) {
  const int dim0 = transposed ? spec.in_ch : spec.out_ch;
  const int dim1 = transposed ? spec.out_ch : spec.in_ch;
  const std::vector<float> wg = read_as<float>(st, key_prefix + "weight_g");
  const std::vector<float> wv = read_as<float>(st, key_prefix + "weight_v");
  H3_CHECK(wg.size() == static_cast<std::size_t>(dim0), "OobleckDecoder: weight_g size mismatch at " + key_prefix);
  H3_CHECK(wv.size() == std::size_t(dim0) * std::size_t(dim1) * std::size_t(spec.taps),
           "OobleckDecoder: weight_v size mismatch at " + key_prefix);

  std::vector<float> folded(wv.size());
  h3::kernels::weight_norm_fold(wg.data(), wv.data(), dim0, dim1, spec.taps, 0, folded.data());
  h3::kernels::pack_conv1d_weight(folded.data(), host_buf + spec.weight, spec.out_ch, spec.in_ch, spec.taps,
                                  transposed);

  if (spec.has_bias) {
    read_into(st, key_prefix + "bias", host_buf + spec.bias, static_cast<std::size_t>(spec.out_ch));
  }
}

void load_snake_weights(const Safetensors& st, const std::string& key_prefix, const OobleckDecoder::SnakeSpec& spec,
                        float* host_buf) {
  const std::vector<float> log_a = read_as<float>(st, key_prefix + "alpha");
  const std::vector<float> log_b = read_as<float>(st, key_prefix + "beta");
  H3_CHECK(log_a.size() == static_cast<std::size_t>(spec.ch) && log_b.size() == static_cast<std::size_t>(spec.ch),
           "OobleckDecoder: SnakeBeta alpha/beta size mismatch at " + key_prefix);
  float* dst_a = host_buf + spec.alpha;
  float* dst_inv_b = host_buf + spec.inv_beta;
  for (int i = 0; i < spec.ch; ++i) {
    dst_a[i] = std::exp(log_a[static_cast<std::size_t>(i)]);
    dst_inv_b[i] = 1.0f / (std::exp(log_b[static_cast<std::size_t>(i)]) + k_snake_eps);
  }
}

float* alloc_seq_floats(nn::Ctx& c, const h3::kernels::Seq1d& seq) {
  return static_cast<float*>(c.alloc_ws(seq.floats() * sizeof(float)).data);
}

void run_conv(nn::Ctx& c, const float* w_dev, bool tf32, const nn::Workspace& ws,
              const OobleckDecoder::ConvSpec& spec, const h3::kernels::Seq1d& x, int stride, int dilation, int pad,
              const h3::kernels::Seq1d& y, bool accumulate) {
  if (c.is_measuring()) return;
  const h3::kernels::Conv1dParams p{spec.in_ch, spec.out_ch, spec.taps, stride, dilation, pad, 1, accumulate, tf32};
  const float* bias = spec.has_bias ? (w_dev + spec.bias) : nullptr;
  h3::kernels::conv1d(x, w_dev + spec.weight, bias, p, y, ws.data, ws.bytes, c.stream);
}

void run_conv_transpose(nn::Ctx& c, const float* w_dev, bool tf32, const nn::Workspace& ws,
                        const OobleckDecoder::ConvSpec& spec, const h3::kernels::Seq1d& x, int stride,
                        const h3::kernels::Seq1d& y) {
  if (c.is_measuring()) return;
  const int pad = (stride + 1) / 2;
  const h3::kernels::Conv1dParams p{spec.in_ch, spec.out_ch, spec.taps, stride, 1, pad, 1, false, tf32};
  const float* bias = spec.has_bias ? (w_dev + spec.bias) : nullptr;
  h3::kernels::conv_transpose1d(x, w_dev + spec.weight, bias, p, y, ws.data, ws.bytes, c.stream);
}

void run_snake(nn::Ctx& c, const float* w_dev, const OobleckDecoder::SnakeSpec& spec, const h3::kernels::Seq1d& x,
               const h3::kernels::Seq1d& y) {
  if (c.is_measuring()) return;
  h3::kernels::snake1d(x, w_dev + spec.alpha, y, c.stream, w_dev + spec.inv_beta);
}

std::size_t max_stage_floats(const OobleckDecoder::Layout& layout, int chunk_steps) {
  int cur_rows = chunk_steps;
  std::size_t best = h3::kernels::Seq1d{nullptr, cur_rows, layout.cfg.latent_dim, k_halo, 1}.floats();
  best = std::max(best, h3::kernels::Seq1d{nullptr, cur_rows, layout.stem.out_ch, k_halo, 1}.floats());
  for (const auto& blk : layout.blocks) {
    cur_rows *= blk.stride;
    best = std::max(best, h3::kernels::Seq1d{nullptr, cur_rows, blk.up.out_ch, k_halo, 1}.floats());
  }
  return best;
}

void run_decode_chunk(nn::Ctx& c, const OobleckDecoder::Layout& layout, const float* w_dev, bool tf32,
                      const nn::Workspace& ws, const float* latent_chunk, int chunk_steps, int trim_steps,
                      int keep_steps, float* pcm_dst) {
  auto scope = c.scope();
  const std::size_t buf_floats = max_stage_floats(layout, chunk_steps);
  float* buf_a = static_cast<float*>(c.alloc_ws(buf_floats * sizeof(float)).data);
  float* buf_b = static_cast<float*>(c.alloc_ws(buf_floats * sizeof(float)).data);
  float* buf_c = static_cast<float*>(c.alloc_ws(buf_floats * sizeof(float)).data);

  const int out_rows = chunk_steps * layout.cfg.downsampling_ratio;
  h3::kernels::Seq1d pcm_dev{nullptr, out_rows, layout.cfg.out_channels, 0, 1};
  pcm_dev.data = alloc_seq_floats(c, pcm_dev);

  if (c.is_measuring()) return;

  h3::kernels::Seq1d lat_in{buf_b, chunk_steps, layout.cfg.latent_dim, k_halo, 1};
  h3::kernels::zero_seq1d_halos(lat_in, c.stream);
  CUDA_CHECK(cudaMemcpyAsync(lat_in.at(0), latent_chunk,
                             std::size_t(chunk_steps) * std::size_t(layout.cfg.latent_dim) * sizeof(float),
                             cudaMemcpyHostToDevice, c.stream));

  float* p_x = buf_a;
  float* p_h = buf_b;
  float* p_g = buf_c;

  int cur_rows = chunk_steps;
  h3::kernels::Seq1d x{p_x, cur_rows, layout.stem.out_ch, 0, 1};
  run_conv(c, w_dev, tf32, ws, layout.stem, lat_in, 1, 1, 3, x, false);

  for (const auto& blk : layout.blocks) {
    h3::kernels::Seq1d h_in{p_h, cur_rows, blk.act.ch, k_halo, 1};
    h3::kernels::zero_seq1d_halos(h_in, c.stream);
    run_snake(c, w_dev, blk.act, x, h_in);

    const int next_rows = cur_rows * blk.stride;
    h3::kernels::Seq1d x_next{p_g, next_rows, blk.up.out_ch, 0, 1};
    run_conv_transpose(c, w_dev, tf32, ws, blk.up, h_in, blk.stride, x_next);
    std::swap(p_x, p_g);
    x = x_next;
    cur_rows = next_rows;

    h3::kernels::Seq1d h_u{p_h, cur_rows, blk.up.out_ch, k_halo, 1};
    h3::kernels::Seq1d g_u{p_g, cur_rows, blk.up.out_ch, 0, 1};
    h3::kernels::zero_seq1d_halos(h_u, c.stream);
    for (const auto& unit : blk.units) {
      run_snake(c, w_dev, unit.act1, x, h_u);
      run_conv(c, w_dev, tf32, ws, unit.conv1, h_u, 1, unit.dilation, 3 * unit.dilation, g_u, false);
      run_snake(c, w_dev, unit.act2, g_u, h_u);
      run_conv(c, w_dev, tf32, ws, unit.conv2, h_u, 1, 1, 0, x, true);
    }
  }

  h3::kernels::Seq1d h_final{p_h, cur_rows, layout.final_act.ch, k_halo, 1};
  h3::kernels::zero_seq1d_halos(h_final, c.stream);
  run_snake(c, w_dev, layout.final_act, x, h_final);
  run_conv(c, w_dev, tf32, ws, layout.final_conv, h_final, 1, 1, 3, pcm_dev, false);
  if (layout.cfg.final_tanh) {
    h3::kernels::tanh_f32(pcm_dev.at(0), pcm_dev.at(0),
                          std::size_t(out_rows) * std::size_t(layout.cfg.out_channels), c.stream);
  }

  const std::size_t src_off =
      std::size_t(trim_steps) * std::size_t(layout.cfg.downsampling_ratio) * std::size_t(layout.cfg.out_channels);
  const std::size_t keep_floats =
      std::size_t(keep_steps) * std::size_t(layout.cfg.downsampling_ratio) * std::size_t(layout.cfg.out_channels);
  CUDA_CHECK(cudaMemcpyAsync(pcm_dst, pcm_dev.at(0) + src_off, keep_floats * sizeof(float), cudaMemcpyDeviceToHost,
                             c.stream));
  gpu::sync_download(c.stream);
}

void run_decode_plan(nn::Ctx& c, const OobleckDecoder::Layout& layout, const float* w_dev, bool tf32,
                     const float* latent_t_c, int steps, float* pcm_out) {
  const nn::Workspace ws = c.alloc_ws(k_gemm_workspace_bytes);
  const int chunk_max = std::min(steps, k_max_chunk_steps);
  if (c.is_measuring()) {
    run_decode_chunk(c, layout, nullptr, tf32, ws, nullptr, chunk_max, 0, chunk_max, nullptr);
    return;
  }

  const bool single_chunk = (steps <= k_max_chunk_steps);
  const int step_stride = single_chunk ? steps : k_chunk_core_steps;
  for (int s0 = 0; s0 < steps; s0 += step_stride) {
    const int s1 = std::min(s0 + step_stride, steps);
    const int lo = single_chunk ? 0 : std::max(0, s0 - k_chunk_halo_steps);
    const int hi = single_chunk ? steps : std::min(steps, s1 + k_chunk_halo_steps);
    const int chunk_steps = hi - lo;
    const float* src = latent_t_c + std::size_t(lo) * std::size_t(layout.cfg.latent_dim);
    float* dst =
        pcm_out + std::size_t(s0) * std::size_t(layout.cfg.downsampling_ratio) * std::size_t(layout.cfg.out_channels);
    run_decode_chunk(c, layout, w_dev, tf32, ws, src, chunk_steps, s0 - lo, s1 - s0, dst);
  }
}

}  // namespace

OobleckConfig OobleckConfig::probe(const Safetensors& st) {
  const std::string prefix = oobleck_prefix(st);
  OobleckConfig cfg;
  const TensorView& stem_v = st.at(prefix + "layers.0.weight_v");
  H3_CHECK(stem_v.shape.size() == 3, "OobleckConfig::probe: stem weight_v must be 3D");
  cfg.latent_dim = static_cast<int>(stem_v.shape[1]);

  int idx = 1;
  int ratio = 1;
  while (st.has(prefix + "layers." + std::to_string(idx) + ".layers.1.weight_v")) {
    const TensorView& up_v = st.at(prefix + "layers." + std::to_string(idx) + ".layers.1.weight_v");
    H3_CHECK(up_v.shape.size() == 3 && (up_v.shape[2] % 2) == 0,
             "OobleckConfig::probe: invalid DecoderBlock upsample weight_v");
    const int in_ch = static_cast<int>(up_v.shape[0]);
    const int out_ch = static_cast<int>(up_v.shape[1]);
    const int stride = static_cast<int>(up_v.shape[2] / 2);
    cfg.block_in_ch.push_back(in_ch);
    cfg.block_out_ch.push_back(out_ch);
    cfg.block_strides.push_back(stride);
    ratio *= stride;
    ++idx;
  }
  H3_CHECK(!cfg.block_strides.empty(), "OobleckConfig::probe: no DecoderBlock layers found");
  cfg.downsampling_ratio = ratio;

  const TensorView& final_v = st.at(prefix + "layers." + std::to_string(idx + 1) + ".weight_v");
  H3_CHECK(final_v.shape.size() == 3, "OobleckConfig::probe: final conv weight_v must be 3D");
  cfg.out_channels = static_cast<int>(final_v.shape[0]);
  return cfg;
}

DecodedAudio resample_and_align(std::span<const float> raw_interleaved_stereo, int frame_count, float fps) {
  H3_CHECK(!raw_interleaved_stereo.empty() && (raw_interleaved_stereo.size() % 2u) == 0u,
           "resample_and_align: expected non-empty interleaved stereo PCM");
  const int raw_frames = static_cast<int>(raw_interleaved_stereo.size() / 2u);
  const media::ResampledAudio res = media::resample_polyphase(raw_interleaved_stereo.data(), raw_frames, 2,
                                                              k_audio_model_rate, 2, k_audio_sample_rate);
  const int target_frames =
      (frame_count > 0 && fps > 0.0f)
          ? static_cast<int>(std::llround(static_cast<double>(frame_count) / static_cast<double>(fps) *
                                          static_cast<double>(k_audio_sample_rate)))
          : res.count;
  H3_CHECK(target_frames > 0, "resample_and_align: target sample count must be positive");

  DecodedAudio out;
  out.samples = target_frames;
  out.channels = 2;
  out.rate = res.rate;
  out.interleaved.assign(static_cast<std::size_t>(target_frames) * 2u, 0.0f);
  const int copy_frames = std::min(target_frames, res.count);
  const float* left = res.samples.data();
  const float* right = res.samples.data() + static_cast<std::size_t>(res.count);
  for (int i = 0; i < copy_frames; ++i) {
    out.interleaved[static_cast<std::size_t>(i) * 2u + 0u] = left[i];
    out.interleaved[static_cast<std::size_t>(i) * 2u + 1u] = right[i];
  }
  return out;
}

OobleckDecoder::OobleckDecoder(Layout layout, Arena weights, int device, bool tf32) noexcept
    : layout_(std::move(layout)), weights_(std::move(weights)), device_(device), tf32_(tf32) {}

OobleckDecoder::~OobleckDecoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  scratch_ = Arena{};
  weights_ = Arena{};
}

OobleckDecoder::OobleckDecoder(OobleckDecoder&& other) noexcept
    : layout_(std::move(other.layout_)),
      weights_(std::move(other.weights_)),
      scratch_(std::move(other.scratch_)),
      device_(other.device_),
      tf32_(other.tf32_) {}

OobleckDecoder& OobleckDecoder::operator=(OobleckDecoder&& other) noexcept {
  if (this != &other) {
    gpu::NothrowDeviceGuard dg(device_);
    scratch_ = Arena{};
    weights_ = Arena{};
    layout_ = std::move(other.layout_);
    weights_ = std::move(other.weights_);
    scratch_ = std::move(other.scratch_);
    device_ = other.device_;
    tf32_ = other.tf32_;
  }
  return *this;
}

std::unique_ptr<OobleckDecoder> OobleckDecoder::load(const std::filesystem::path& path, int device, bool tf32,
                                                     bool final_tanh) {
  try {
    Safetensors st(path, "pretransform.model.decoder.");
    return load(st, device, tf32, final_tanh);
  } catch (const std::exception&) {
    Safetensors full(path);
    return load(full, device, tf32, final_tanh);
  }
}

std::unique_ptr<OobleckDecoder> OobleckDecoder::load(const Safetensors& st, int device, bool tf32, bool final_tanh) {
  gpu::DeviceGuard dg(device);
  const std::string prefix = oobleck_prefix(st);
  Layout layout = build_layout(st, prefix, final_tanh);

  std::vector<float> host_weights(layout.weight_floats, 0.0f);
  load_conv_weights(st, prefix + "layers.0.", layout.stem, false, host_weights.data());
  for (std::size_t b = 0; b < layout.blocks.size(); ++b) {
    const auto& blk = layout.blocks[b];
    const std::string bp = prefix + "layers." + std::to_string(b + 1) + ".";
    load_snake_weights(st, bp + "layers.0.", blk.act, host_weights.data());
    load_conv_weights(st, bp + "layers.1.", blk.up, true, host_weights.data());
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + "layers." + std::to_string(2 + u) + ".";
      load_snake_weights(st, up + "layers.0.", blk.units[u].act1, host_weights.data());
      load_conv_weights(st, up + "layers.1.", blk.units[u].conv1, false, host_weights.data());
      load_snake_weights(st, up + "layers.2.", blk.units[u].act2, host_weights.data());
      load_conv_weights(st, up + "layers.3.", blk.units[u].conv2, false, host_weights.data());
    }
  }
  const std::size_t nb = layout.blocks.size();
  load_snake_weights(st, prefix + "layers." + std::to_string(nb + 1) + ".", layout.final_act, host_weights.data());
  load_conv_weights(st, prefix + "layers." + std::to_string(nb + 2) + ".", layout.final_conv, false,
                    host_weights.data());

  Arena weights_dev;
  weights_dev.resize(layout.weight_bytes);
  CUDA_CHECK(cudaMemcpy(weights_dev.at(0), host_weights.data(), layout.weight_bytes, cudaMemcpyHostToDevice));
  return std::unique_ptr<OobleckDecoder>(new OobleckDecoder(std::move(layout), std::move(weights_dev), device, tf32));
}

std::size_t OobleckDecoder::scratch_bytes(int steps) const {
  H3_CHECK(steps > 0, "OobleckDecoder::scratch_bytes: steps must be positive");
  nn::Ctx m = nn::Ctx::measure();
  run_decode_plan(m, layout_, nullptr, tf32_, nullptr, steps, nullptr);
  return m.total_bytes();
}

std::vector<float> OobleckDecoder::decode_raw(const float* latent_t_c, int steps, cudaStream_t stream) {
  H3_CHECK(latent_t_c != nullptr && steps > 0, "OobleckDecoder::decode_raw: invalid latent or steps");
  gpu::DeviceGuard dg(device_);
  const std::size_t need = scratch_bytes(steps);
  if (scratch_.capacity() < need) scratch_.resize(need);

  std::vector<float> pcm(std::size_t(steps) * std::size_t(layout_.cfg.downsampling_ratio) *
                         std::size_t(layout_.cfg.out_channels));
  const auto* w_dev = reinterpret_cast<const float*>(weights_.at(0));
  nn::Ctx c = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_decode_plan(c, layout_, w_dev, tf32_, latent_t_c, steps, pcm.data());
  return pcm;
}

DecodedAudio OobleckDecoder::decode(const float* latent_t_c, int steps, int frame_count, float fps,
                                    cudaStream_t stream) {
  const std::vector<float> raw = decode_raw(latent_t_c, steps, stream);
  return resample_and_align(raw, frame_count, fps);
}

}  // namespace h3::magi2
