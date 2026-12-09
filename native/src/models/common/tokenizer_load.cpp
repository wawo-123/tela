#include "models/common/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::text_encoder {

namespace {

using detail::k_metaspace;

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("tokenizer: cannot open " + path.string());
  const std::streamsize size = in.tellg();
  std::string out(std::size_t(std::max<std::streamsize>(size, 0)), '\0');
  in.seekg(0);
  if (size > 0 && !in.read(out.data(), size)) throw std::runtime_error("tokenizer: failed reading " + path.string());
  return out;
}

template <class Map, class IntT>
bool insert_vocab_id(Map& vocab, std::string& key, IntT val) {
  if constexpr (std::is_signed_v<IntT>) {
    if (val < 0 || val > std::numeric_limits<std::int32_t>::max()) return false;
  } else {
    if (val > static_cast<IntT>(std::numeric_limits<std::int32_t>::max())) return false;
  }
  vocab.emplace(std::move(key), static_cast<std::int32_t>(val));
  return true;
}

template <class Map>
struct VocabSax : nlohmann::json::json_sax_t {
  Map& vocab;
  int depth = 0;
  std::string current_key;

  explicit VocabSax(Map& v) : vocab(v) {}

  bool null() override { return false; }
  bool boolean(bool) override { return false; }
  bool number_integer(number_integer_t val) override { return depth == 1 && insert_vocab_id(vocab, current_key, val); }
  bool number_unsigned(number_unsigned_t val) override { return depth == 1 && insert_vocab_id(vocab, current_key, val); }
  bool number_float(number_float_t, const string_t&) override { return false; }
  bool string(string_t&) override { return false; }
  bool binary(binary_t&) override { return false; }
  bool start_object(std::size_t) override { return ++depth == 1; }
  bool end_object() override { return --depth >= 0; }
  bool start_array(std::size_t) override { return false; }
  bool end_array() override { return false; }
  bool key(string_t& val) override {
    current_key = std::move(val);
    return true;
  }
  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};

struct DomCapture {
  nlohmann::json root;
  std::vector<nlohmann::json*> stack;
  std::string pending_key;
  bool active = false;

  void begin() {
    root = nullptr;
    stack.clear();
    pending_key.clear();
    active = true;
  }

  nlohmann::json* slot() {
    if (stack.empty()) return &root;
    nlohmann::json* top = stack.back();
    if (top->is_array()) {
      top->emplace_back();
      return &top->back();
    }
    return &(*top)[std::move(pending_key)];
  }

  bool value(nlohmann::json v) {
    *slot() = std::move(v);
    if (stack.empty()) active = false;
    return true;
  }

  bool start_object() {
    nlohmann::json* s = slot();
    *s = nlohmann::json::object();
    stack.push_back(s);
    return true;
  }

  bool end_object() {
    if (stack.empty()) return false;
    stack.pop_back();
    if (stack.empty()) active = false;
    return true;
  }

  bool start_array() {
    nlohmann::json* s = slot();
    *s = nlohmann::json::array();
    stack.push_back(s);
    return true;
  }

  bool end_array() {
    if (stack.empty()) return false;
    stack.pop_back();
    if (stack.empty()) active = false;
    return true;
  }

  bool key(std::string& k) {
    pending_key = std::move(k);
    return true;
  }
};

template <class Map>
struct UnifiedJsonSax : nlohmann::json::json_sax_t {
  Map& vocab;
  std::vector<std::pair<std::string, std::string>> raw_merges;
  DomCapture added_cap, normalizer_cap, pre_cap, post_cap;
  DomCapture* active_cap = nullptr;
  std::string model_type, unk_token, error;
  bool byte_fallback = false, fuse_unk = false, ignore_merges = false;

  int depth = 0;
  bool in_model = false, in_vocab = false, in_merges = false, in_merge_pair = false;
  std::string top_key, model_key, vocab_key;
  std::vector<std::string> pair_elems;

  explicit UnifiedJsonSax(Map& v) : vocab(v) {}

  bool finish_cap(bool ok) {
    if (active_cap && !active_cap->active) active_cap = nullptr;
    return ok;
  }

  bool null() override {
    if (active_cap) return finish_cap(active_cap->value(nullptr));
    if (depth == 0 || in_vocab || in_merges || in_merge_pair) {
      error = "unexpected null";
      return false;
    }
    return true;
  }

  bool boolean(bool val) override {
    if (active_cap) return finish_cap(active_cap->value(val));
    if (depth == 0 || in_vocab || in_merges || in_merge_pair) {
      error = "unexpected boolean";
      return false;
    }
    if (depth == 2 && in_model) {
      if (model_key == "byte_fallback") byte_fallback = val;
      else if (model_key == "fuse_unk") fuse_unk = val;
      else if (model_key == "ignore_merges") ignore_merges = val;
    }
    return true;
  }

  bool number_integer(number_integer_t val) override {
    if (active_cap) return finish_cap(active_cap->value(val));
    if (depth == 3 && in_vocab) {
      if (!insert_vocab_id(vocab, vocab_key, val)) {
        error = "vocab id out of range";
        return false;
      }
      return true;
    }
    if (depth == 0 || in_merges || in_merge_pair) {
      error = "unexpected integer";
      return false;
    }
    return true;
  }

  bool number_unsigned(number_unsigned_t val) override {
    if (active_cap) return finish_cap(active_cap->value(val));
    if (depth == 3 && in_vocab) {
      if (!insert_vocab_id(vocab, vocab_key, val)) {
        error = "vocab id out of range";
        return false;
      }
      return true;
    }
    if (depth == 0 || in_merges || in_merge_pair) {
      error = "unexpected unsigned integer";
      return false;
    }
    return true;
  }

  bool number_float(number_float_t val, const string_t&) override {
    if (active_cap) return finish_cap(active_cap->value(val));
    if (depth == 0 || in_vocab || in_merges || in_merge_pair) {
      error = "unexpected float";
      return false;
    }
    return true;
  }

  bool string(string_t& val) override {
    if (active_cap) return finish_cap(active_cap->value(std::move(val)));
    if (depth == 0 || in_vocab) {
      error = "unexpected string";
      return false;
    }
    if (depth == 4 && in_merge_pair) {
      if (pair_elems.size() >= 2) {
        error = "merge pair array has more than 2 elements";
        return false;
      }
      pair_elems.push_back(std::move(val));
    } else if (depth == 3 && in_merges) {
      const std::size_t sp = val.find(' ');
      if (sp == std::string::npos || sp == 0 || sp + 1 >= val.size()) {
        error = "malformed merge string";
        return false;
      }
      raw_merges.emplace_back(val.substr(0, sp), val.substr(sp + 1));
    } else if (depth == 2 && in_model) {
      if (model_key == "type") model_type = std::move(val);
      else if (model_key == "unk_token") unk_token = std::move(val);
    }
    return true;
  }

  bool binary(binary_t&) override { return false; }

  bool start_object(std::size_t) override {
    if (active_cap) return finish_cap(active_cap->start_object());
    ++depth;
    if (depth == 2 && top_key == "model") in_model = true;
    else if (depth == 3 && in_model && model_key == "vocab") in_vocab = true;
    else if (in_vocab || in_merges || in_merge_pair) {
      error = "unexpected object";
      return false;
    }
    return true;
  }

  bool end_object() override {
    if (active_cap) return finish_cap(active_cap->end_object());
    if (depth == 3 && in_vocab) in_vocab = false;
    else if (depth == 2 && in_model) in_model = false;
    return --depth >= 0;
  }

  bool start_array(std::size_t) override {
    if (active_cap) return finish_cap(active_cap->start_array());
    if (depth == 0 || in_vocab || in_merge_pair) {
      error = "unexpected array";
      return false;
    }
    ++depth;
    if (depth == 3 && in_model && model_key == "merges") in_merges = true;
    else if (depth == 4 && in_merges) {
      in_merge_pair = true;
      pair_elems.clear();
    }
    return true;
  }

  bool end_array() override {
    if (active_cap) return finish_cap(active_cap->end_array());
    if (depth == 4 && in_merge_pair) {
      if (pair_elems.size() != 2 || pair_elems[0].empty() || pair_elems[1].empty()) {
        error = "malformed merge pair array";
        return false;
      }
      raw_merges.emplace_back(std::move(pair_elems[0]), std::move(pair_elems[1]));
      in_merge_pair = false;
    } else if (depth == 3 && in_merges) {
      in_merges = false;
    }
    return --depth >= 0;
  }

  bool key(string_t& val) override {
    if (active_cap) return active_cap->key(val);
    if (depth == 1) {
      top_key = std::move(val);
      if (top_key == "added_tokens") active_cap = &added_cap;
      else if (top_key == "normalizer") active_cap = &normalizer_cap;
      else if (top_key == "pre_tokenizer") active_cap = &pre_cap;
      else if (top_key == "post_processor") active_cap = &post_cap;
      if (active_cap) active_cap->begin();
    } else if (depth == 2 && in_model) {
      model_key = std::move(val);
    } else if (depth == 3 && in_vocab) {
      vocab_key = std::move(val);
    }
    return true;
  }

  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};

std::optional<std::string> read_token_name(const nlohmann::json& j, const char* key) {
  if (!j.is_object() || !j.contains(key) || j[key].is_null()) return std::nullopt;
  const auto& v = j[key];
  if (v.is_string()) return v.get<std::string>();
  if (v.is_object() && v.contains("content") && v["content"].is_string()) return v["content"].get<std::string>();
  return std::nullopt;
}

std::optional<std::int32_t> parse_token_id(std::string_view s) noexcept {
  if (s.empty()) return std::nullopt;
  std::int64_t v = 0;
  const char* end = s.data() + s.size();
  const auto [ptr, ec] = std::from_chars(s.data(), end, v);
  if (ec != std::errc{} || ptr != end || v < 0 || v > std::numeric_limits<std::int32_t>::max()) return std::nullopt;
  return static_cast<std::int32_t>(v);
}

void collect_added_decoder(const nlohmann::json& cfg, std::unordered_map<std::string, std::int32_t>& added_map) {
  if (!cfg.is_object() || !cfg.contains("added_tokens_decoder") || !cfg["added_tokens_decoder"].is_object()) return;
  for (const auto& [id_str, entry] : cfg["added_tokens_decoder"].items()) {
    if (!entry.is_object() || !entry.contains("content") || !entry["content"].is_string()) continue;
    const auto id = parse_token_id(id_str);
    if (!id) continue;
    const std::string content = entry["content"].get<std::string>();
    if (!content.empty()) added_map.try_emplace(content, *id);
  }
}

template <class Lookup>
void apply_config_specials(const nlohmann::json& cfg, TokenizerConfig& out, const Lookup& lookup,
                           bool overwrite_add_bos) {
  if (!cfg.is_object()) return;
  if (!out.bos_id) {
    if (const auto tok = read_token_name(cfg, "bos_token")) out.bos_id = lookup(*tok);
  }
  if (!out.eos_id) {
    if (const auto tok = read_token_name(cfg, "eos_token")) out.eos_id = lookup(*tok);
  }
  if (cfg.contains("add_bos_token") && cfg["add_bos_token"].is_boolean()) {
    const bool v = cfg["add_bos_token"].get<bool>();
    if (overwrite_add_bos || v) out.add_bos_token = v;
  }
}

void inspect_normalizer(const nlohmann::json& norm, TokenizerConfig& cfg, bool& replace_space,
                        PrependMetaspace& prepend_meta, bool& apply_nfc) {
  if (!norm.is_object()) return;
  const std::string type = norm.value("type", std::string{});
  if (type == "Sequence" && norm.contains("normalizers") && norm["normalizers"].is_array()) {
    for (const auto& sub : norm["normalizers"]) inspect_normalizer(sub, cfg, replace_space, prepend_meta, apply_nfc);
    return;
  }
  if (type == "NFC") {
    apply_nfc = true;
  } else if (type == "Replace" && norm.contains("pattern") && norm["pattern"].is_object() &&
             norm["pattern"].value("String", std::string{}) == " " &&
             norm.value("content", std::string{}) == k_metaspace) {
    replace_space = true;
    cfg.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
  } else if (type == "Prepend" && norm.value("prepend", std::string{}) == k_metaspace) {
    prepend_meta = PrependMetaspace::always;
    cfg.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
  }
}

void inspect_pre_rule(const nlohmann::json& pre, TokenizerConfig& cfg, bool& replace_space,
                      PrependMetaspace& prepend_meta) {
  if (!pre.is_object()) return;
  const std::string type = pre.value("type", std::string{});
  if (type == "Sequence" && pre.contains("pretokenizers") && pre["pretokenizers"].is_array()) {
    for (const auto& sub : pre["pretokenizers"]) inspect_pre_rule(sub, cfg, replace_space, prepend_meta);
    return;
  }
  if (type == "Split" && pre.contains("pattern") && pre["pattern"].is_object()) {
    const auto& pat = pre["pattern"];
    if (pat.value("String", std::string{}) == " " && pre.value("behavior", std::string{}) == "MergedWithPrevious" &&
        !pre.value("invert", false)) {
      cfg.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
    } else if (pat.contains("Regex") && pat["Regex"].is_string()) {
      const std::string& rx = pat["Regex"].get_ref<const std::string&>();
      if (rx.find("4e00") != std::string::npos || rx.find("4E00") != std::string::npos ||
          rx.find("\xE4\xB8\x80") != std::string::npos || rx.find("\\p{Han}") != std::string::npos ||
          rx.find("\\p{Unified_Ideograph}") != std::string::npos) {
        cfg.isolate_cjk = true;
      }
    }
  } else if (type == "Metaspace") {
    replace_space = true;
    const std::string scheme = pre.value("prepend_scheme", std::string("always"));
    if (scheme == "never") prepend_meta = PrependMetaspace::never;
    else if (scheme == "first") prepend_meta = PrependMetaspace::first;
    else prepend_meta = PrependMetaspace::always;
    cfg.pre_tokenizer = PreTokenizer::sentencepiece_bpe;
  }
}

template <class Lookup>
void inspect_post_rule(const nlohmann::json& post, TokenizerConfig& cfg, const Lookup& lookup) {
  if (!post.is_object()) return;
  const std::string type = post.value("type", std::string{});
  if (type == "Sequence" && post.contains("processors") && post["processors"].is_array()) {
    for (const auto& sub : post["processors"]) inspect_post_rule(sub, cfg, lookup);
    return;
  }
  if (type == "TemplateProcessing" && post.contains("single") && post["single"].is_array() &&
      !post["single"].empty()) {
    const auto& first = post["single"][0];
    if (first.is_object() && first.contains("SpecialToken") && first["SpecialToken"].is_object()) {
      const std::string key = first["SpecialToken"].value("id", std::string{});
      std::optional<std::int32_t> id;
      if (post.contains("special_tokens") && post["special_tokens"].is_object() &&
          post["special_tokens"].contains(key)) {
        const auto& st = post["special_tokens"][key];
        if (st.is_object() && st.contains("ids") && st["ids"].is_array() && !st["ids"].empty() &&
            st["ids"][0].is_number_integer()) {
          id = st["ids"][0].get<std::int32_t>();
        }
      }
      if (!id && !key.empty()) id = lookup(key);
      if (id) {
        cfg.bos_id = *id;
        cfg.add_bos_token = true;
      }
    }
  }
}

template <class Map>
void build_merge_table(BpeMergeTable& merges, const Map& vocab,
                       std::span<const std::pair<std::string, std::string>> raw_merges) {
  merges.reset(raw_merges.size());
  std::string merged;
  std::int32_t rank = 0;
  for (const auto& [left, right] : raw_merges) {
    merged.clear();
    merged.reserve(left.size() + right.size());
    merged.append(left);
    merged.append(right);
    const auto l = vocab.find(std::string_view(left));
    const auto r = vocab.find(std::string_view(right));
    const auto m = vocab.find(std::string_view(merged));
    if (l != vocab.end() && r != vocab.end() && m != vocab.end()) {
      merges.insert(BpeMergeTable::pair_key(l->second, r->second), rank, m->second);
    }
    ++rank;
  }
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& path,
                     std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  byte_ids_.fill(-1);
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    load_json(path, path.parent_path(), extra_added);
    return;
  }
  const std::filesystem::path unified = path / "tokenizer.json";
  if (std::filesystem::is_regular_file(unified, ec)) {
    load_json(unified, path, extra_added);
    return;
  }
  load_legacy(path, extra_added);
}

void Tokenizer::load_json(const std::filesystem::path& json_path, const std::filesystem::path& cfg_dir,
                          std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  vocab_.reserve(300000);
  const std::string json_buf = read_file(json_path);
  UnifiedJsonSax<VocabMap> sax(vocab_);
  if (!nlohmann::json::sax_parse(json_buf, &sax) || sax.depth != 0) {
    throw std::runtime_error("tokenizer: malformed tokenizer.json in " + json_path.string() +
                             (sax.error.empty() ? "" : ": " + sax.error));
  }
  if (sax.model_type != "BPE") {
    throw std::runtime_error("tokenizer: unsupported model.type '" + sax.model_type + "' in " + json_path.string());
  }
  if (vocab_.empty()) throw std::runtime_error("tokenizer: empty vocab in " + json_path.string());

  config_.byte_fallback = sax.byte_fallback;
  fuse_unk_ = sax.fuse_unk;
  ignore_merges_ = sax.ignore_merges;
  if (!sax.unk_token.empty()) {
    if (const auto it = vocab_.find(sax.unk_token); it != vocab_.end()) unk_id_ = it->second;
  }

  inspect_normalizer(sax.normalizer_cap.root, config_, replace_space_with_metaspace_, prepend_metaspace_, apply_nfc_);
  inspect_pre_rule(sax.pre_cap.root, config_, replace_space_with_metaspace_, prepend_metaspace_);

  std::unordered_map<std::string, std::int32_t> added_map;
  if (sax.added_cap.root.is_array()) {
    for (const auto& entry : sax.added_cap.root) {
      if (!entry.is_object() || !entry.contains("content") || !entry.contains("id")) continue;
      if (!entry["content"].is_string() || !entry["id"].is_number_integer()) continue;
      const std::int64_t id = entry["id"].get<std::int64_t>();
      if (id < 0 || id > std::numeric_limits<std::int32_t>::max()) continue;
      const std::string content = entry["content"].get<std::string>();
      if (!content.empty()) added_map.emplace(content, static_cast<std::int32_t>(id));
    }
  }

  nlohmann::json sibling_cfg;
  std::error_code ec;
  const std::filesystem::path cfg_path = cfg_dir / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(cfg_path, ec)) {
    sibling_cfg = nlohmann::json::parse(read_file(cfg_path));
    collect_added_decoder(sibling_cfg, added_map);
  }

  finalize_added(added_map, extra_added);
  build_merge_table(merges_, vocab_, sax.raw_merges);
  populate_byte_ids();

  const auto lookup = [this](std::string_view tok) { return find_special_id(tok); };
  inspect_post_rule(sax.post_cap.root, config_, lookup);
  apply_config_specials(sibling_cfg, config_, lookup, false);

  if (config_.pre_tokenizer == PreTokenizer::sentencepiece_bpe) {
    if (!config_.bos_id) config_.bos_id = find_special_id("<bos>");
    if (!config_.eos_id) config_.eos_id = find_special_id("<eos>");
  }
}

void Tokenizer::load_legacy(const std::filesystem::path& dir,
                            std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  config_.pre_tokenizer = PreTokenizer::gpt2_bpe;
  apply_nfc_ = true;
  vocab_.reserve(550000);
  {
    const std::string json_buf = read_file(dir / "vocab.json");
    VocabSax<VocabMap> sax(vocab_);
    if (!nlohmann::json::sax_parse(json_buf, &sax) || sax.depth != 0)
      throw std::runtime_error("tokenizer: malformed vocab.json in " + dir.string());
  }

  std::vector<std::pair<std::string, std::string>> raw_merges;
  raw_merges.reserve(200000);
  {
    const std::string merges_buf = read_file(dir / "merges.txt");
    const std::string_view sv(merges_buf);
    std::size_t pos = 0;
    bool first_non_empty = true;
    while (pos < sv.size()) {
      std::size_t nl = sv.find('\n', pos);
      if (nl == std::string_view::npos) nl = sv.size();
      std::string_view line = sv.substr(pos, nl - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      pos = nl + 1;
      if (line.empty()) continue;
      if (first_non_empty) {
        first_non_empty = false;
        if (line.starts_with("#version:")) continue;
      }
      const std::size_t sp = line.find(' ');
      if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size()) continue;
      raw_merges.emplace_back(std::string(line.substr(0, sp)), std::string(line.substr(sp + 1)));
    }
  }
  build_merge_table(merges_, vocab_, raw_merges);

  const auto cfg = nlohmann::json::parse(read_file(dir / "tokenizer_config.json"));
  std::unordered_map<std::string, std::int32_t> added_map;
  collect_added_decoder(cfg, added_map);
  finalize_added(added_map, extra_added);
  populate_byte_ids();

  const auto lookup = [this](std::string_view tok) { return find_special_id(tok); };
  apply_config_specials(cfg, config_, lookup, true);
}

void Tokenizer::finalize_added(std::unordered_map<std::string, std::int32_t>& added_map,
                               std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  for (const auto& [tok, id] : extra_added) added_map.try_emplace(std::string(tok), id);
  added_.assign(added_map.begin(), added_map.end());
  std::sort(added_.begin(), added_.end(), [](const auto& a, const auto& b) {
    return a.first.size() != b.first.size() ? a.first.size() > b.first.size() : a.second < b.second;
  });
  for (auto& bucket : added_by_first_) bucket.clear();
  for (std::size_t i = 0; i < added_.size(); ++i) {
    if (!added_[i].first.empty()) {
      added_by_first_[static_cast<unsigned char>(added_[i].first[0])].push_back(i);
    }
  }
}

}  // namespace h3::text_encoder
