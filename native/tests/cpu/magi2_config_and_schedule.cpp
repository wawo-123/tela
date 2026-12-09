#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/kernels/patch.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt_format.h"
#include "models/magi2/schedule.h"
#include "synth_safetensors.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

using namespace h3;
using namespace h3::magi2;
namespace fs = std::filesystem;

namespace {

void add_magi2_adapters(test_synth::StBuilder& b, int adapter_dim, int video_ch, int audio_ch, int text_ch,
                        int head_dim) {
  b.add_zeros("pre_adapter.video_embedder.weight", Dtype::f32, {adapter_dim, video_ch});
  b.add_zeros("pre_adapter.video_embedder.bias", Dtype::f32, {adapter_dim});
  b.add_zeros("pre_adapter.audio_embedder.weight", Dtype::f32, {adapter_dim, audio_ch});
  b.add_zeros("pre_adapter.audio_embedder.bias", Dtype::f32, {adapter_dim});
  b.add_zeros("pre_adapter.text_embedder.weight", Dtype::f32, {adapter_dim, text_ch});
  b.add_zeros("pre_adapter.text_embedder.bias", Dtype::f32, {adapter_dim});
  b.add_zeros("pre_adapter.rope.bands", Dtype::f32, {head_dim / 8});
  b.add_zeros("post_adapter.final_norm_video.weight", Dtype::f32, {adapter_dim});
  b.add_zeros("post_adapter.final_linear_video.weight", Dtype::f32, {video_ch, adapter_dim});
  b.add_zeros("post_adapter.final_norm_audio.weight", Dtype::f32, {adapter_dim});
  b.add_zeros("post_adapter.final_linear_audio.weight", Dtype::f32, {audio_ch, adapter_dim});
}

void add_magi2_layer(test_synth::StBuilder& b, int idx, int hidden, int q_heads, int kv_heads, int head_dim,
                     int num_mod, int mhc_streams, bool has_sinks, bool is_moe, int dense_inter, int moe_heads,
                     int moe_experts, int moe_d_head, int moe_d_expert) {
  const std::string p = "block.layers." + std::to_string(idx) + ".";
  const int q_size = q_heads * head_dim;
  const int kv_size = kv_heads * head_dim;
  b.add_zeros(p + "attention.pre_norm.weight", Dtype::f32, {num_mod * hidden});
  b.add_zeros(p + "attention.q_norm.weight", Dtype::f32, {num_mod * head_dim});
  b.add_zeros(p + "attention.k_norm.weight", Dtype::f32, {num_mod * head_dim});
  b.add_zeros(p + "attention.linear_qkv.weight", Dtype::bf16, {num_mod * (q_size + 2 * kv_size), hidden});
  b.add_zeros(p + "attention.linear_g.weight", Dtype::bf16, {num_mod * q_heads, hidden});
  b.add_zeros(p + "attention.linear_proj.weight", Dtype::bf16, {num_mod * hidden, q_size});
  if (has_sinks) b.add_zeros(p + "attention.sinks", Dtype::f32, {1, q_heads});

  if (mhc_streams > 1) {
    b.add_zeros(p + "mhc_norm.weight", Dtype::f32, {num_mod * mhc_streams * hidden});
    b.add_zeros(p + "mhc_bias_pre_attn", Dtype::f32, {mhc_streams});
    b.add_zeros(p + "mhc_bias_post_attn", Dtype::f32, {mhc_streams});
    b.add_zeros(p + "mhc_bias_res_attn", Dtype::f32, {mhc_streams, mhc_streams});
    b.add_zeros(p + "mhc_alpha_pre_attn", Dtype::f32, {1});
    b.add_zeros(p + "mhc_phi_fused_attn", Dtype::f32,
                {mhc_streams * hidden, mhc_streams + mhc_streams + mhc_streams * mhc_streams});
  }

  if (is_moe) {
    b.add_zeros(p + "mlp.pre_norm.weight", Dtype::f32, {3 * hidden});
    b.add_zeros(p + "mlp.split_linear.weight", Dtype::bf16, {moe_heads * moe_d_head, hidden});
    b.add_zeros(p + "mlp.merge_linear.weight", Dtype::bf16, {hidden, moe_heads * moe_d_head});
    b.add_zeros(p + "mlp.shared_expert_fc1.weight", Dtype::bf16, {2 * moe_d_expert, hidden});
    b.add_zeros(p + "mlp.shared_expert_fc2.weight", Dtype::bf16, {hidden, moe_d_expert});
    b.add_zeros(p + "mlp.modality_specific_shared_expert_fc1.weight", Dtype::bf16, {3 * 2 * moe_d_expert, hidden});
    b.add_zeros(p + "mlp.modality_specific_shared_expert_fc2.weight", Dtype::bf16, {3 * hidden, moe_d_expert});
    b.add_zeros(p + "mlp.moe_mlp.gate", Dtype::f32, {moe_heads * moe_experts, moe_d_head});
    b.add_zeros(p + "mlp.moe_mlp.W_gate", Dtype::bf16, {moe_heads * moe_experts, moe_d_head, moe_d_expert});
    b.add_zeros(p + "mlp.moe_mlp.W_up", Dtype::bf16, {moe_heads * moe_experts, moe_d_head, moe_d_expert});
    b.add_zeros(p + "mlp.moe_mlp.W_down", Dtype::bf16, {moe_heads * moe_experts, moe_d_expert, moe_d_head});
  } else {
    b.add_zeros(p + "mlp.pre_norm.weight", Dtype::f32, {num_mod * hidden});
    b.add_zeros(p + "mlp.up_gate_proj.weight", Dtype::bf16, {num_mod * 2 * dense_inter, hidden});
    b.add_zeros(p + "mlp.down_proj.weight", Dtype::bf16, {num_mod * hidden, dense_inter});
  }
}

void test_config_probing(const fs::path& root) {
  {
    test_synth::StBuilder b;
    constexpr int k_hidden = 64, k_qh = 4, k_kvh = 4, k_hd = 16, k_streams = 4;
    add_magi2_adapters(b, k_hidden * k_streams, 48, 64, 5120, k_hd);
    for (int i = 0; i < 6; ++i) {
      const bool is_mm = (i == 0 || i == 1 || i == 4 || i == 5);
      add_magi2_layer(b, i, k_hidden, k_qh, k_kvh, k_hd, is_mm ? 3 : 1, k_streams, true, !is_mm, 128, 4, 8, 16, 32);
    }
    const fs::path p = root / "preview.safetensors";
    b.write(p);
    const Safetensors st(p);
    check::require(is_preview_checkpoint(st), "expected preview checkpoint");
    check::require(!is_refiner_checkpoint(st), "preview must not match refiner");
    validate_preview_checkpoint(st);
    const BackboneConfig cfg = BackboneConfig::load(st);
    check::require(cfg.layers == 6 && cfg.hidden == k_hidden && cfg.q_heads == k_qh && cfg.kv_heads == k_kvh,
                   "preview backbone dims mismatch");
    check::require(cfg.head_dim == k_hd && cfg.mhc_streams == k_streams && cfg.has_sinks && cfg.has_attn_gate,
                   "preview mHC/sinks mismatch");
    check::require(cfg.moe_heads == 4 && cfg.moe_experts == 8 && cfg.moe_d_head == 16 && cfg.moe_d_expert == 32,
                   "preview MoE dims mismatch");
    check::require(cfg.block_kinds[0] == BlockKind::mm_dense && cfg.block_kinds[2] == BlockKind::mh_moe &&
                       cfg.block_kinds[5] == BlockKind::mm_dense,
                   "preview block_kinds mismatch");
    check::require(cfg.time_channel_dim == 64 && cfg.shift == 7.0f, "preview defaults mismatch");

    const fs::path bad_json = root / "bad_preview.json";
    check::write_text(bad_json, R"({"arch_config": {"num_layers": 99}})");
    const std::string mismatch = check::error_of([&] { (void)BackboneConfig::load(st, bad_json); });
    check::require(!mismatch.empty(), "sidecar JSON mismatch must throw ValidationError");
  }

  {
    test_synth::StBuilder b;
    constexpr int k_hidden = 64, k_qh = 4, k_kvh = 2, k_hd = 16;
    add_magi2_adapters(b, k_hidden, 48, 64, 5120, k_hd);
    for (int i = 0; i < 6; ++i) {
      const bool is_mm = (i == 0 || i == 1 || i == 4 || i == 5);
      add_magi2_layer(b, i, k_hidden, k_qh, k_kvh, k_hd, is_mm ? 3 : 1, 1, false, false, 128, 0, 0, 0, 0);
    }
    const fs::path p = root / "refiner.safetensors";
    b.write(p);
    const Safetensors st(p);
    check::require(is_refiner_checkpoint(st) && !is_preview_checkpoint(st), "refiner classifier mismatch");
    const std::string reject = check::error_of([&] { validate_preview_checkpoint(st); });
    check::require(reject.find("Refiner") != std::string::npos, "refiner passed as preview must throw crisply");
    validate_refiner_checkpoint(st);
    const BackboneConfig cfg = BackboneConfig::load(st);
    check::require(cfg.layers == 6 && cfg.mhc_streams == 1 && !cfg.has_sinks && cfg.q_heads == 4 && cfg.kv_heads == 2,
                   "refiner dims mismatch");
    check::require(cfg.block_kinds[0] == BlockKind::mm_dense && cfg.block_kinds[2] == BlockKind::shared_dense,
                   "refiner block_kinds mismatch");
    check::require(cfg.local_attn_layers.size() == 6 && cfg.local_attn_layers[0] == 1 && cfg.shift == 5.0f,
                   "refiner defaults mismatch");
  }

  {
    test_synth::StBuilder b;
    constexpr int k_layers = 80, k_hidden = 16, k_qh = 2, k_kvh = 2, k_hd = 8, k_streams = 8;
    add_magi2_adapters(b, k_hidden * k_streams, 48, 64, 5120, k_hd);
    for (int i = 0; i < k_layers; ++i) {
      const bool is_mm = (i < 2 || i >= k_layers - 2);
      add_magi2_layer(b, i, k_hidden, k_qh, k_kvh, k_hd, is_mm ? 3 : 1, k_streams, true, !is_mm, 32, 2, 4, 8, 16);
    }
    const fs::path p = root / "model_480b_80l.safetensors";
    b.write(p);
    const Safetensors st(p);
    const BackboneConfig cfg = BackboneConfig::load(st);
    check::require(cfg.layers == 80 && cfg.mhc_streams == 8 && cfg.block_kinds.size() == 80,
                   "80L 8-stream 480B probing failed");
  }

  {
    test_synth::StBuilder b;
    const std::string pfx = "pretransform.model.decoder.";
    b.add_zeros(pfx + "layers.0.weight_v", Dtype::f32, {16, 64, 7});
    b.add_zeros(pfx + "layers.1.layers.1.weight_v", Dtype::f32, {16, 8, 16});
    b.add_zeros(pfx + "layers.2.layers.1.weight_v", Dtype::f32, {8, 4, 8});
    b.add_zeros(pfx + "layers.4.weight_v", Dtype::f32, {2, 4, 7});
    const fs::path p = root / "oobleck_synth.safetensors";
    b.write(p);
    const Safetensors st(p, pfx);
    const OobleckConfig ocfg = OobleckConfig::probe(st);
    check::require(ocfg.latent_dim == 64 && ocfg.out_channels == 2 && ocfg.downsampling_ratio == 32 &&
                       ocfg.block_strides.size() == 2 && ocfg.block_strides[0] == 8 && ocfg.block_strides[1] == 4,
                   "OobleckConfig::probe mismatch");
  }
}

void test_schedules_and_unipc() {
  const std::vector<float> sigmas = zero_snr_ddpm_sigmas(1000, false, true);
  check::require(sigmas.size() == 1000, "ZeroSNRDDPM size != 1000");
  check::require(sigmas.back() == 0.0f, "ZeroSNRDDPM terminal sigma must be exact 0.0");

  std::vector<double> ref(1000);
  const double s0 = std::sqrt(0.00085), s1 = std::sqrt(0.0120);
  double prod = 1.0;
  for (int i = 0; i < 1000; ++i) {
    const double b = std::pow(s0 + (s1 - s0) * double(i) / 999.0, 2.0);
    prod *= (1.0 - b);
    ref[static_cast<std::size_t>(i)] = std::sqrt(prod);
  }
  const double a0 = ref.front(), at = ref.back();
  for (double& v : ref) v = (v - at) * (a0 / (a0 - at));
  check::require(check::rel_l2(sigmas, ref) < 1e-6, "ZeroSNRDDPM rel_l2 vs FP64 exceeded 1e-6");
  check::require(std::fabs(double(sigmas[220]) - 0.838910401) < 1e-6, "ZeroSNRDDPM sigmas[220] mismatch");

  const FlowUniPcSchedule sched = FlowUniPcSchedule::make(5, 5.0f, 2, true);
  check::require(sched.steps() == 5 && sched.sigmas.size() == 6 && sched.sigmas.back() == 0.0f,
                 "FlowUniPcSchedule shape mismatch");
  check::require(std::fabs(double(sched.sigmas[0]) - 0.9998) < 1e-5, "FlowUniPc sigmas[0] mismatch");

  FlowUniPcHostSolver solver(sched);
  const std::vector<float> x0_true = {1.25f, -0.75f, 0.5f, 2.0f};
  const std::vector<float> eps = {-0.5f, 1.5f, -1.0f, 0.25f};
  std::vector<float> x(x0_true.size());
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = (1.0f - sched.sigmas[0]) * x0_true[i] + sched.sigmas[0] * eps[i];
  std::vector<float> vel(x0_true.size());
  for (std::size_t i = 0; i < x.size(); ++i) vel[i] = eps[i] - x0_true[i];
  for (int step = 0; step < sched.steps(); ++step) {
    solver.step(x, vel);
    for (float v : x) check::require(std::isfinite(v), "FlowUniPc produced non-finite value");
  }
  check::require(check::rel_l2(x, x0_true) < 1e-5, "FlowUniPc exact linear flow recovery failed");
}

void test_refiner_csr_and_resample() {
  const kernels::BlockWindowSpec spec{63, 68, 120, 8, 4, 4, 2, 2, 2, 512, 64};
  const kernels::BlockWindowCsr csr = kernels::build_block_window_csr(spec);
  check::require(csr.nt == 8 && csr.nh == 17 && csr.nw == 30 && csr.num_blocks == 4080,
                 "Refiner 63x68x120 block grid mismatch");
  check::require(csr.padded_video_tokens == 522240, "Refiner padded_video_tokens != 522240");
  check::require(csr.tile_offsets.size() == static_cast<std::size_t>(csr.q_tiles + 1), "CSR offsets size mismatch");
  check::require(csr.tile_offsets.front() == 0, "CSR offsets[0] != 0");
  for (std::size_t i = 0; i + 1 < csr.tile_offsets.size(); ++i) {
    check::require(csr.tile_offsets[i] <= csr.tile_offsets[i + 1], "CSR offsets not monotonic");
  }
  for (std::int32_t k : csr.tile_keys) {
    check::require(k >= 0 && k < csr.kv_tiles, "CSR tile_key out of bounds");
  }

  const int last_blk = (7 * csr.nh + 0) * csr.nw + 0;
  check::require(csr.tile_valid_mask[static_cast<std::size_t>(2 * last_blk)] == ~0ull,
                 "t_blk=7 first tile must have all 64 valid bits");
  check::require(csr.tile_valid_mask[static_cast<std::size_t>(2 * last_blk + 1)] == ((1ull << 48) - 1ull),
                 "t_blk=7 second tile must have 48 valid + 16 masked bits");

  const int interior_blk = (3 * csr.nh + 8) * csr.nw + 15;
  const int interior_q_tile = 2 * interior_blk;
  const int interior_deg = csr.tile_offsets[static_cast<std::size_t>(interior_q_tile + 1)] -
                           csr.tile_offsets[static_cast<std::size_t>(interior_q_tile)];
  check::require(interior_deg == 125 * 2 + 8, "interior 5x5x5 block + 512 tail tiles degree mismatch");

  constexpr int k_raw_frames = 512000;
  std::vector<float> pcm(static_cast<std::size_t>(k_raw_frames) * 2u, 0.0f);
  for (int i = 0; i < k_raw_frames; ++i) {
    const float s = std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 51200.0f);
    pcm[static_cast<std::size_t>(i) * 2u + 0u] = s;
    pcm[static_cast<std::size_t>(i) * 2u + 1u] = -s;
  }
  const DecodedAudio audio = resample_and_align(pcm, 250, 25.0f);
  check::require(audio.rate == 44100 && audio.samples == 441000 && audio.interleaved.size() == 882000u,
                 "resample_and_align 51200->44100 exact count/rate mismatch");
}

void test_options_and_prompt_format() {
  const auto defs = option_defs();
  bool saw_refiner = false, saw_audio_cfg = false;
  for (const auto& d : defs) {
    if (d.key == "refiner" || d.key == "video-vae" || d.key == "audio-vae") {
      check::require(d.http == engine::HttpPolicy::deny, "path option must have HttpPolicy::deny");
      if (d.key == "refiner") saw_refiner = true;
    } else {
      check::require(d.http == engine::HttpPolicy::allow, "scalar option must have HttpPolicy::allow");
      if (d.key == "audio-cfg") saw_audio_cfg = true;
    }
  }
  check::require(saw_refiner && saw_audio_cfg, "missing expected MAGI-2 OptionDefs");

  const std::vector<std::string_view> pairs = {
      "refiner=/tmp/refiner", "audio-cfg=6.5", "refiner-steps=5", "shift=7.0", "spark=on", "spark-topk=0.3",
      "quant=refiner=int8",
  };
  const engine::Options base = engine::parse(pairs);
  const magi2::Options opts = magi2::parse(base);
  check::require(opts.refiner == "/tmp/refiner" && opts.audio_cfg == 6.5f && opts.refiner_steps == 5 &&
                     opts.shift == 7.0f && opts.use_spark && opts.spark_topk == 0.3f && opts.refiner_quant == "int8",
                 "magi2::parse failed");

  const std::vector<std::string_view> bad_pairs = {"quant=refiner=bogus"};
  const engine::Options bad_base = engine::parse(bad_pairs);
  check::require(!check::error_of([&] { magi2::validate(bad_base); }).empty(), "invalid refiner quant must throw");

  const std::string md = json_to_compact_markdown(R"({
    "global_layer": {"context": "Rainy Tokyo street", "empty_str": "   ", "empty_arr": [], "keep_zero": 0, "tags": ["neon", "night"]},
    "shots": [{"desc": "Wide shot", "note": null}]
  })");
  check::require(md.find("# global_layer") != std::string::npos && md.find("context:Rainy Tokyo street") != std::string::npos &&
                     md.find("keep_zero:0") != std::string::npos && md.find("tags:neon | night") != std::string::npos &&
                     md.find("empty_str") == std::string::npos && md.find("## shots1") != std::string::npos,
                 "json_to_compact_markdown mismatch:\n" + md);

  const std::string plain = "A cat jumping over a fence";
  check::require(json_to_compact_markdown(plain) == plain, "plain text must pass through unchanged");

  const std::vector<int> fig_ids = {1, 2};
  const std::string ensured = ensure_figure_tokens(R"({"global_layer": {"context": "Hero walks"}})", fig_ids);
  check::require(ensured.find("<Figure 1>") != std::string::npos && ensured.find("<Figure 2>") != std::string::npos,
                 "ensure_figure_tokens missing <Figure 1>/<Figure 2>");
  const std::string formatted = format_prompt(R"({"global_layer": {"context": "Hero walks"}})", fig_ids);
  const auto spans = find_figure_byte_spans(formatted, fig_ids);
  check::require(spans.size() == 2 && formatted.substr(spans[0].begin, spans[0].end - spans[0].begin) == "<Figure 1>" &&
                     formatted.substr(spans[1].begin, spans[1].end - spans[1].begin) == "<Figure 2>",
                 "find_figure_byte_spans mismatch");

  h3_picture sheets[2] = {};
  h3_inputs in{};
  in.sheets = sheets;
  in.sheet_count = 2;
  const std::vector<int> ids = figure_ids_from_inputs(in);
  check::require(ids.size() == 2 && ids[0] == 1 && ids[1] == 2, "figure_ids_from_inputs mismatch");
  check::require(k_default_negative_prompt.find("Bright tones") == 0 &&
                     k_default_negative_prompt.find("autotune artifacts") != std::string_view::npos,
                 "k_default_negative_prompt mismatch");
}

}  // namespace

int main() {
  return check::run("magi2_config_and_schedule", [] {
    check::ScratchDir root("magi2_config_and_schedule");
    test_config_probing(root.dir);
    test_schedules_and_unipc();
    test_refiner_csr_and_resample();
    test_options_and_prompt_format();
  });
}
