#pragma once

#include "h3/engine.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::magi2 {

inline constexpr std::string_view k_default_negative_prompt =
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound"
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, "
    "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, "
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky "
    "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, "
    "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts";

struct ByteSpan {
  std::int32_t begin = 0;
  std::int32_t end = 0;
};

struct TokenSpan {
  std::int32_t begin = 0;
  std::int32_t end = 0;
};

struct RefImageLatent {
  std::vector<float> latent;
  int c = 0;
  int h = 0;
  int w = 0;
  int figure_id = 1;
  std::vector<float> special_token;
};

struct Conditioning {
  std::vector<float> text_embeds;
  int text_len = 0;
  int text_ch = 0;
  std::vector<float> neg_text_embeds;
  int neg_text_len = 0;
  std::vector<RefImageLatent> ref_latents;
  std::vector<TokenSpan> ref_token_spans;
};

std::string json_to_compact_markdown(std::string_view text, bool omit_section_leaf_keys = false);
std::string ensure_figure_tokens(std::string_view prompt, std::span<const int> figure_ids);
std::string format_prompt(std::string_view raw_prompt, std::span<const int> figure_ids = {});
std::vector<int> figure_ids_from_inputs(const h3_inputs& in);
std::vector<ByteSpan> find_figure_byte_spans(std::string_view formatted_prompt, std::span<const int> figure_ids);

}  // namespace h3::magi2
