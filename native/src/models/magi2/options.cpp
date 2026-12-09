#include "models/magi2/options.h"

#include "core/parse.h"

#include <cmath>
#include <string>
#include <string_view>
#include <utility>

namespace h3::magi2 {

namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::positive;
using parse::set_opt_path;
using parse::split_pair;
using parse::toggle;

void apply_magi2_quant(Options& opts, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() ||
      value.find('=', eq + 1) != std::string_view::npos) {
    fail("quant", value, "wanted <part>=<type> (MAGI-2 extra part: refiner)");
  }
  const std::string part = ascii_lower(value.substr(0, eq));
  const std::string type = ascii_lower(value.substr(eq + 1));
  if (part != "refiner") {
    fail("quant", value, "unknown MAGI-2 quant part '" + part + "' (expected refiner)");
  }
  static constexpr std::pair<std::string_view, std::string_view> k_refiner_quant[] = {
      {"auto", "auto"}, {"bf16", "bf16"}, {"int8", "int8"}, {"int4", "w4a8"}, {"w4a8", "w4a8"},
  };
  opts.refiner_quant = std::string(named("quant", value, k_refiner_quant, type));
  opts.has_explicit_refiner_quant = (opts.refiner_quant != "auto");
}

void apply_extra_pair(Options& opts, std::string_view raw) {
  const auto [norm, value, _] = split_pair(raw, true);
  if (norm == "refiner") {
    set_opt_path(opts.refiner, norm, value);
    opts.has_explicit_refiner = true;
    if (opts.refiner.empty()) opts.no_refiner = true;
  } else if (norm == "video-vae") {
    set_opt_path(opts.video_vae, norm, value);
    opts.has_explicit_video_vae = true;
  } else if (norm == "audio-vae") {
    set_opt_path(opts.audio_vae, norm, value);
    opts.has_explicit_audio_vae = true;
  } else if (norm == "no-refiner") {
    opts.no_refiner = toggle(norm, value);
  } else if (norm == "audio-cfg") {
    const float v = number<float>(norm, value, value);
    if (v < 0.0f) fail(norm, value, "must be 0 or more");
    opts.audio_cfg = v;
  } else if (norm == "refiner-cfg") {
    const float v = number<float>(norm, value, value);
    if (v < 0.0f) fail(norm, value, "must be 0 or more");
    opts.refiner_cfg = v;
  } else if (norm == "refiner-steps") {
    const int n = number<int>(norm, value, value);
    if (n < 1) fail(norm, value, "must be 1 or more");
    opts.refiner_steps = n;
  } else if (norm == "shift") {
    opts.shift = positive<float>(norm, value, value);
    opts.has_explicit_shift = true;
  } else if (norm == "refiner-shift") {
    opts.refiner_shift = positive<float>(norm, value, value);
    opts.has_explicit_refiner_shift = true;
  } else if (norm == "spark") {
    opts.use_spark = toggle(norm, value);
  } else if (norm == "spark-topk") {
    const float topk = number<float>(norm, value, value);
    if (!(topk > 0.0f && topk <= 1.0f)) fail(norm, value, "must be in (0, 1]");
    opts.spark_topk = topk;
    opts.use_spark = true;
  } else if (norm == "quant") {
    apply_magi2_quant(opts, value);
  } else {
    throw engine::ValidationError("unknown MAGI-2 option '" + norm + "'", norm);
  }
}

}  // namespace

std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  using R = engine::OptionRole;
  static constexpr engine::OptionDef k_defs[] = {
      {"refiner", K::model_asset, H::deny, R::none, "diffusion_models"},
      {"video-vae", K::model_asset, H::deny, R::none, "vae"},
      {"audio-vae", K::model_asset, H::deny, R::none, "vae"},
      {"no-refiner", K::flag, H::allow},
      {"audio-cfg", K::number, H::allow},
      {"refiner-cfg", K::number, H::allow},
      {"refiner-steps", K::integer, H::allow},
      {"shift", K::number, H::allow},
      {"refiner-shift", K::number, H::allow},
      {"spark", K::flag, H::allow},
      {"spark-topk", K::number, H::allow},
  };
  return k_defs;
}

Options parse(const engine::Options& common) {
  Options opts;
  static_cast<engine::Options&>(opts) = common;
  if (opts.steps == 0) opts.steps = 100;
  if (!opts.has_explicit_cfg) opts.cfg_scale = 5.0f;
  if (!opts.has_explicit_sampler) opts.sampler_name = "flow_unipc";

  const std::vector<std::string> extras = std::move(opts.extra);
  opts.extra.clear();
  for (const std::string& raw : extras) apply_extra_pair(opts, raw);
  return opts;
}

void validate(const engine::Options& common) { (void)parse(common); }

}  // namespace h3::magi2
