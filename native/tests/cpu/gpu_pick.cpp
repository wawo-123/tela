#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/common/vram.h"
#include "models/h3/options.h"
#include "gpu/profile.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <tuple>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;

namespace {

gpu::Facts facts(int cc, int sms, std::size_t l2_mib, std::size_t vram_gib) {
  return {.cc = cc, .sms = sms, .l2 = l2_mib << 20, .smem_per_sm = 100 << 10, .smem = 99 << 10, .vram = vram_gib << 30,
          .has_fp8 = cc >= 89, .has_fp4 = cc == 120 || cc == 121};
}

void write_tiny_st(const fs::path& path, const std::vector<std::string>& names) {
  const std::vector<float> dummy = {1.0f, 2.0f};
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(names.size());
  for (const std::string& n : names) {
    views.push_back({n, TensorView{Dtype::f32, {2}, reinterpret_cast<const std::byte*>(dummy.data()),
                                   dummy.size() * sizeof(float)}});
  }
  write_safetensors(path, views);
}


void test_dram_peak() {
  struct Bus {
    const char* gpu;
    int mem_clock_khz;
    int bus_bits;
    bool is_integrated;
    double peak_gbps;
  };
  const Bus buses[] = {
      {"RTX 3090", 9751000, 384, false, 936.096},
      {"RTX 4090", 10501000, 384, false, 1008.096},
      {"A100 40GB", 1215000, 5120, false, 1555.2},
      {"GB10", 8533000, 256, true, 273.056},
  };
  for (const Bus& bus : buses) {
    const double peak = gpu::dram_peak_gbps(bus.mem_clock_khz, bus.bus_bits, bus.is_integrated);
    check::require(std::fabs(peak - bus.peak_gbps) <= 1e-9 * bus.peak_gbps,
                   std::string(bus.gpu) + " DRAM peak, expected " + std::to_string(bus.peak_gbps) +
                       " GB/s, got " + std::to_string(peak));
  }
  check::require(std::fabs(gpu::dram_peak_gbps(8533000, 256, false) - 546.112) <= 1e-9 * 546.112,
                 "the discrete rule would count the GB10 bus twice");
  check::require(gpu::dram_peak_gbps(0, 256, true) == 0.0 && gpu::dram_peak_gbps(8533000, 0, true) == 0.0,
                 "a missing clock or bus width peaks at zero");
}

}

int main() {
  return check::run("gpu_pick", [] {
    test_dram_peak();
    const gpu::Facts rtx3090 = facts(86, 82, 6, 24);
    const gpu::Facts rtx4090 = facts(89, 128, 72, 24);
    const gpu::Facts h100 = facts(90, 132, 50, 80);
    const gpu::Facts b200 = facts(100, 148, 128, 192);
    const gpu::Facts rtx5090 = facts(120, 170, 96, 32);
    const gpu::Facts gb10 = facts(121, 48, 24, 128);

    struct Row {
      const char* gpu;
      gpu::Facts facts;
      gpu::Support support;
      const char* default_precision;
      const char* int4_precision;
    };
    const std::vector<Row> rows = {
        {"3090", rtx3090, gpu::Support::tested, "int8.base.mma_int8.mma_int8", "int4.w4a8.mma_int8.mma_int8"},
        {"4090", rtx4090, gpu::Support::tested, "int8.base.mma_fp8.mma_fp8", "int4.w4a8.mma_fp8.mma_fp8"},
        {"5090", rtx5090, gpu::Support::tested, "int8.base.mma_fp8.mma_fp8", "int4.w4a8.mma_fp8.mma_fp8"},
        {"gb10", gb10, gpu::Support::tested, "int8.base.mma_fp8.mma_fp8", "int4.w4a8.mma_fp8.mma_fp8"},
    };
    for (const Row& row : rows) {
      const gpu::Profile profile = gpu::pick(row.facts, {});
      check::require(profile.support == row.support, std::string(row.gpu) + " support");
      check::require(gpu::name(profile.precision) == row.default_precision,
                     std::string(row.gpu) + " default precision, got " + gpu::name(profile.precision));
      check::require(profile.residency == gpu::Residency::keep, std::string(row.gpu) + " residency");
      check::require(profile.facts.sms == row.facts.sms, std::string(row.gpu) + " keeps its facts");

      const gpu::Profile w4 = gpu::pick(row.facts, {.weights = linear::Format::int4});
      check::require(gpu::name(w4.precision) == row.int4_precision,
                     std::string(row.gpu) + " weights=int4 defaults to w4a8, got " + gpu::name(w4.precision));

      const gpu::Profile w4a8 = gpu::pick(row.facts, {.weights = linear::Format::int4, .linear = linear::Path::w4a8});
      check::require(gpu::name(w4a8.precision) == row.int4_precision,
                     std::string(row.gpu) + " explicit dit=w4a8, got " + gpu::name(w4a8.precision));
    }

    for (const auto& [name, cc, sms, l2, vram_gb, want_prec] :
         std::vector<std::tuple<const char*, int, int, std::size_t, std::size_t, const char*>>{
             {"rtx2060-6gb", 75, 30, 3, 6, "int8.base.mma_int8.mma_int8"},
             {"rtx3070-8gb", 86, 46, 4, 8, "int8.base.mma_int8.mma_int8"},
             {"rtx4070-12gb", 89, 46, 36, 12, "int8.base.mma_fp8.mma_fp8"},
             {"rtx4080-16gb", 89, 76, 64, 16, "int8.base.mma_fp8.mma_fp8"},
             {"rtx5080-16gb", 120, 84, 64, 16, "int8.base.mma_fp8.mma_fp8"},
         }) {
      const gpu::Facts consumer = facts(cc, sms, l2, vram_gb);
      const gpu::Profile p = gpu::pick(consumer, {});
      check::require(gpu::name(p.precision) == want_prec && p.facts.vram == (vram_gb << 30),
                     std::string(name) + " precision and VRAM facts");
      const std::size_t inflated_cuda_free = (vram_gb + 16) << 30;
      const std::size_t physical_nvml_free = (vram_gb - 2) << 30;
      const std::size_t wddm_budget = vram::usable_from_free(inflated_cuda_free, physical_nvml_free, true, 0, 0, 0);
      check::require(wddm_budget == vram::budget_from_raw(physical_nvml_free) && wddm_budget < consumer.vram,
                     std::string(name) + " WDDM free-VRAM clamp must stay below physical VRAM");
    }

    const gpu::Overrides explicit_w4a4{.weights = linear::Format::int4, .linear = linear::Path::base};
    check::require(gpu::name(gpu::pick(rtx3090, explicit_w4a4).precision) == "int4.base.mma_int8.mma_int8",
                   "explicit dit=w4a4 succeeds on sm_86");
    check::require(gpu::name(gpu::pick(rtx4090, explicit_w4a4).precision) == "int4.base.mma_fp8.mma_fp8",
                   "explicit dit=w4a4 succeeds on sm_89");
    for (const std::pair<const char*, gpu::Facts>& sm90plus :
         std::vector<std::pair<const char*, gpu::Facts>>{{"9.0", h100}, {"12.0", rtx5090}, {"12.1", gb10}}) {
      const std::string err = check::error_of([&] { gpu::pick(sm90plus.second, explicit_w4a4); });
      check::require(err.find("dit=w4a4") != std::string::npos && err.find(sm90plus.first) != std::string::npos &&
                         err.find("dit=w4a8") != std::string::npos,
                     std::string("explicit dit=w4a4 must fail cleanly on ") + sm90plus.first + ", got: " + err);
    }

    gpu::Overrides overrides;
    overrides.dense = attn::Path::mma_int8_f16;
    check::require(gpu::pick(rtx4090, overrides).precision.dense == attn::Path::mma_int8_f16, "attn-dense=f16 wins on a 4090");
    overrides = {};
    overrides.dense = attn::Path::mma_fp8;
    check::require(gpu::pick(rtx5090, overrides).precision.dense == attn::Path::mma_fp8, "attn-dense=fp8 wins on a 5090");
    overrides = {};
    overrides.weights = linear::Format::bf16;
    overrides.sparse = attn::Path::mma_int8_f16;
    overrides.residency = gpu::Residency::park;
    const gpu::Profile forced = gpu::pick(rtx3090, overrides);
    check::require(forced.precision.weights == linear::Format::bf16 && forced.precision.sparse == attn::Path::mma_int8_f16 &&
                       forced.residency == gpu::Residency::park && gpu::name(forced.precision) == "bf16.base.mma_int8.mma_int8_f16",
                   "weights, sparse and residency overrides win on a 3090, got " + gpu::name(forced.precision));

    overrides = {};
    overrides.dense = attn::Path::mma_fp8;
    const std::string message = check::error_of([&] { gpu::pick(rtx3090, overrides); });
    check::require(message.find("attn-dense=mma_fp8") != std::string::npos, "attn-dense=mma_fp8 on 3090 facts throws naming it, got: " + message);

    check::require(!gpu::supported(attn::Path::mma_fp8, rtx3090) && gpu::supported(attn::Path::mma_fp8, rtx4090) &&
                       gpu::supported(attn::Path::mma_int8_f16, rtx3090) && gpu::supported(attn::Path::mma_int8, rtx3090),
                   "supported(attn::Path) follows has_fp8");
    check::require(!gpu::supported(attn::Path::mma_fp4, rtx3090) && !gpu::supported(attn::Path::mma_fp4, rtx4090) &&
                       !gpu::supported(attn::Path::mma_fp4, h100) && !gpu::supported(attn::Path::mma_fp4, b200) &&
                       gpu::supported(attn::Path::mma_fp4, rtx5090) && gpu::supported(attn::Path::mma_fp4, gb10),
                   "supported(attn::Path::mma_fp4) allows strictly sm_120/sm_121");
    const gpu::Overrides explicit_attn_fp4{.dense = attn::Path::mma_fp4, .sparse = attn::Path::mma_fp4};
    check::require(gpu::name(gpu::pick(rtx5090, explicit_attn_fp4).precision) == "int8.base.mma_fp4.mma_fp4" &&
                       gpu::name(gpu::pick(gb10, explicit_attn_fp4).precision) == "int8.base.mma_fp4.mma_fp4",
                   "explicit attn=fp4 selects mma_fp4 on sm_120 and sm_121");
    for (const gpu::Facts& non_sm120 : {rtx3090, rtx4090, h100, b200}) {
      const std::string err = check::error_of([&] { gpu::pick(non_sm120, explicit_attn_fp4); });
      check::require(err.find("attn-dense=fp4") != std::string::npos && err.find("Blackwell") != std::string::npos,
                     "explicit attn=fp4 must fail cleanly outside sm_120/sm_121, got: " + err);
    }
    check::require(gpu::supported(linear::Format::int4, linear::Path::base, rtx3090) &&
                       gpu::supported(linear::Format::int4, linear::Path::base, rtx4090) &&
                       !gpu::supported(linear::Format::int4, linear::Path::base, h100) &&
                       !gpu::supported(linear::Format::int4, linear::Path::base, rtx5090) &&
                       !gpu::supported(linear::Format::int4, linear::Path::base, gb10) &&
                       gpu::supported(linear::Format::int4, linear::Path::w4a8, h100) &&
                       gpu::supported(linear::Format::int4, linear::Path::w4a8, rtx5090) &&
                       gpu::supported(linear::Format::int4, linear::Path::w4a8, gb10),
                   "supported(Format, Path) rejects W4A4 on sm_90+ and allows W4A8 everywhere");
    check::require(!gpu::supported(linear::Format::nvfp4, linear::Path::base, rtx3090) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::base, rtx4090) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::base, h100) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::base, b200) &&
                       gpu::supported(linear::Format::nvfp4, linear::Path::base, rtx5090) &&
                       gpu::supported(linear::Format::nvfp4, linear::Path::base, gb10) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, rtx3090) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, rtx4090) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, h100) &&
                       !gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, b200) &&
                       gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, rtx5090) &&
                       gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, gb10),
                   "supported(Format::nvfp4, Path) allows base and w4a8 strictly on sm_120/sm_121");

    const gpu::Overrides explicit_nvfp4{.weights = linear::Format::nvfp4};
    check::require(gpu::name(gpu::pick(rtx5090, explicit_nvfp4).precision) == "nvfp4.base.mma_fp8.mma_fp8",
                   "explicit dit=nvfp4 selects nvfp4.base on sm_120");
    check::require(gpu::name(gpu::pick(gb10, explicit_nvfp4).precision) == "nvfp4.base.mma_fp8.mma_fp8",
                   "explicit dit=nvfp4 selects nvfp4.base on sm_121");
    for (const gpu::Facts& non_sm120 : {rtx3090, rtx4090, h100, b200}) {
      const std::string err = check::error_of([&] { gpu::pick(non_sm120, explicit_nvfp4); });
      check::require(err.find("dit=nvfp4") != std::string::npos && err.find("Blackwell") != std::string::npos,
                     "explicit dit=nvfp4 must fail cleanly outside sm_120/sm_121, got: " + err);
    }
    check::require(
        gpu::name(gpu::pick(rtx5090, {.weights = linear::Format::nvfp4, .linear = linear::Path::w4a8}).precision) ==
            "nvfp4.w4a8.mma_fp8.mma_fp8",
        "nvfp4 + w4a8 selects nvfp4.w4a8 on sm_120");
    check::require(
        gpu::name(gpu::pick(gb10, {.weights = linear::Format::nvfp4, .linear = linear::Path::w4a8}).precision) ==
            "nvfp4.w4a8.mma_fp8.mma_fp8",
        "nvfp4 + w4a8 selects nvfp4.w4a8 on sm_121");

    const model::Options default_opts{};
    check::require(default_opts.vae_decode_precision == vae::DecodePrecision::int8 &&
                       engine::CodecPaths{}.vae_decode_precision == vae::DecodePrecision::int8,
                   "vae-video-dec defaults to int8 in Options and CodecPaths");

    model::Options vae_int4_opts{};
    vae_int4_opts.vae_decode_precision = vae::DecodePrecision::int4;
    check::require(gpu::name(model::pick_profile(rtx3090, vae_int4_opts).precision) == "int8.base.mma_int8.mma_int8",
                   "vae-video-dec=int4 allowed on sm_86");
    check::require(gpu::name(model::pick_profile(rtx4090, vae_int4_opts).precision) == "int8.base.mma_fp8.mma_fp8",
                   "vae-video-dec=int4 allowed on sm_89");
    for (const std::pair<const char*, gpu::Facts>& sm90plus :
         std::vector<std::pair<const char*, gpu::Facts>>{{"9.0", h100}, {"12.0", rtx5090}, {"12.1", gb10}}) {
      const std::string err = check::error_of([&] { model::pick_profile(sm90plus.second, vae_int4_opts); });
      check::require(err.find("vae-video-dec=int4") != std::string::npos && err.find(sm90plus.first) != std::string::npos &&
                         err.find("vae-video-dec=int8") != std::string::npos,
                     std::string("vae-video-dec=int4 must fail cleanly on ") + sm90plus.first + ", got: " + err);
    }

    const fs::path scratch = fs::temp_directory_path() / ("tela_gpu_pick_" + std::to_string(os::process_id()));
    fs::create_directories(scratch);
    const auto cleanup = [&] {
      std::error_code ec;
      fs::remove_all(scratch, ec);
    };
    try {
      const fs::path int8_ckpt = scratch / "base_int8.safetensors";
      const fs::path int4_ckpt = scratch / "self_int4.safetensors";
      const fs::path nvfp4_ckpt = scratch / "self_nvfp4.safetensors";
      write_tiny_st(int8_ckpt, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                                "model.diffusion_model.condition_proj.weight"});
      write_tiny_st(int4_ckpt, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                                "model.diffusion_model.condition_proj.weight", "blocks.0.attn.qkv_proj.q_weight"});
      {
        const std::vector<float> dummy_f32 = {1.0f, 2.0f};
        const std::vector<std::uint8_t> dummy_u8(8, 0x25u);
        const std::vector<std::uint8_t> dummy_sf(2, 0x38u);
        const float s2 = 0.01f;
        const std::vector<std::pair<std::string, TensorView>> views = {
            {"model.diffusion_model.adaln_t_table",
             {Dtype::f32, {2}, reinterpret_cast<const std::byte*>(dummy_f32.data()), 8}},
            {"model.diffusion_model.token_refiner.final_norm.weight",
             {Dtype::f32, {2}, reinterpret_cast<const std::byte*>(dummy_f32.data()), 8}},
            {"model.diffusion_model.condition_proj.weight",
             {Dtype::f32, {2}, reinterpret_cast<const std::byte*>(dummy_f32.data()), 8}},
            {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
             {Dtype::u8, {1, 8}, reinterpret_cast<const std::byte*>(dummy_u8.data()), dummy_u8.size()}},
            {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
             {Dtype::f8_e4m3, {1, 2}, reinterpret_cast<const std::byte*>(dummy_sf.data()), dummy_sf.size()}},
            {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale_2",
             {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&s2), sizeof(s2)}},
        };
        write_safetensors(nvfp4_ckpt, views);
      }

      model::Options opts_int8{};
      opts_int8.checkpoint = int8_ckpt;
      model::Options opts_int4{};
      opts_int4.checkpoint = int4_ckpt;
      model::Options opts_nvfp4{};
      opts_nvfp4.checkpoint = nvfp4_ckpt;

      for (const Row& row : rows) {
        check::require(gpu::name(model::pick_profile(row.facts, opts_int8).precision) == row.default_precision,
                       std::string(row.gpu) + " INT8 checkpoint stays int8.base");
        check::require(gpu::name(model::pick_profile(row.facts, opts_int4).precision) == row.int4_precision,
                       std::string(row.gpu) + " self-contained INT4 checkpoint auto-selects int4.w4a8");
      }

      check::require(gpu::name(model::pick_profile(rtx5090, opts_nvfp4).precision) == "nvfp4.base.mma_fp8.mma_fp8",
                     "self-contained NVFP4 checkpoint auto-selects nvfp4.base on sm_120");
      check::require(gpu::name(model::pick_profile(gb10, opts_nvfp4).precision) == "nvfp4.base.mma_fp8.mma_fp8",
                     "self-contained NVFP4 checkpoint auto-selects nvfp4.base on sm_121");
      for (const gpu::Facts& non_sm120 : {rtx3090, rtx4090, h100, b200}) {
        check::require(check::error_of([&] { model::pick_profile(non_sm120, opts_nvfp4); }).find("dit=nvfp4") !=
                           std::string::npos,
                       "self-contained NVFP4 checkpoint rejected outside sm_120/sm_121");
      }

      model::Options opts_int4_w4a4 = opts_int4;
      opts_int4_w4a4.overrides = explicit_w4a4;
      check::require(gpu::name(model::pick_profile(rtx4090, opts_int4_w4a4).precision) == "int4.base.mma_fp8.mma_fp8",
                     "explicit dit=w4a4 on INT4 checkpoint works on sm_89");
      check::require(check::error_of([&] { model::pick_profile(rtx5090, opts_int4_w4a4); }).find("dit=w4a4") != std::string::npos,
                     "explicit dit=w4a4 on INT4 checkpoint rejected on sm_120");
      cleanup();
    } catch (...) {
      cleanup();
      throw;
    }
  });
}
