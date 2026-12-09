#pragma once

#include "engine/options.h"
#include "engine/pipeline.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace h3::magi2 {

struct Options : engine::Options {
  Options() {
    sampler_name = "flow_unipc";
    steps = 100;
    cfg_scale = 5.0f;
  }

  std::filesystem::path refiner;
  std::filesystem::path video_vae;
  std::filesystem::path audio_vae;
  std::string refiner_quant = "auto";

  bool no_refiner = false;
  float audio_cfg = 7.0f;
  float refiner_cfg = 2.0f;
  int refiner_steps = 5;
  float shift = 7.0f;
  float refiner_shift = 5.0f;
  bool use_spark = false;
  float spark_topk = 0.25f;

  bool has_explicit_refiner = false;
  bool has_explicit_video_vae = false;
  bool has_explicit_audio_vae = false;
  bool has_explicit_refiner_quant = false;
  bool has_explicit_shift = false;
  bool has_explicit_refiner_shift = false;
};

std::span<const engine::OptionDef> option_defs() noexcept;
Options parse(const engine::Options& common);
void validate(const engine::Options& common);

}  // namespace h3::magi2
