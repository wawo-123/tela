#include "models/magi2/prompt_format.h"

#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

namespace h3::magi2 {

namespace {

using Json = nlohmann::ordered_json;

bool is_primitive(const Json& v) noexcept { return !v.is_object() && !v.is_array(); }

bool is_whitespace_only(std::string_view s) noexcept {
  for (char ch : s) {
    if (!std::isspace(static_cast<unsigned char>(ch))) return false;
  }
  return true;
}

std::string inline_string(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') {
      out += "\\n";
      ++i;
    } else if (s[i] == '\n') {
      out += "\\n";
    } else if (s[i] == '\r') {
      out += "\\r";
    } else if (s[i] == '\t') {
      out += "\\t";
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string primitive_to_text(const Json& v) {
  if (v.is_string()) return inline_string(v.get_ref<const std::string&>());
  if (v.is_null()) return "null";
  if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
  return v.dump();
}

bool filter_empty(const Json& in, Json& out) {
  if (in.is_null()) return false;
  if (in.is_string()) {
    if (is_whitespace_only(in.get_ref<const std::string&>())) return false;
    out = in;
    return true;
  }
  if (in.is_object()) {
    Json kept = Json::object();
    for (const auto& [k, v] : in.items()) {
      Json child;
      if (filter_empty(v, child)) kept[k] = std::move(child);
    }
    if (kept.empty()) return false;
    out = std::move(kept);
    return true;
  }
  if (in.is_array()) {
    Json kept = Json::array();
    for (const auto& item : in) {
      Json child;
      if (filter_empty(item, child)) kept.push_back(std::move(child));
    }
    if (kept.empty()) return false;
    out = std::move(kept);
    return true;
  }
  out = in;
  return true;
}

bool list_is_simple(const Json& arr) noexcept {
  if (!arr.is_array()) return false;
  for (const auto& item : arr) {
    if (!is_primitive(item)) return false;
  }
  return true;
}

bool child_is_simple_for_line(const Json& child) noexcept {
  return is_primitive(child) || (child.is_array() && list_is_simple(child));
}

std::string make_heading(int level, std::string_view title) {
  constexpr int k_max_heading = 6;
  if (level <= k_max_heading) {
    const int n = std::max(1, level);
    return std::string(static_cast<std::size_t>(n), '#') + " " + std::string(title);
  }
  return "*" + std::string(title) + "*";
}

std::string render_inline_list(const Json& arr) {
  std::string out;
  bool first = true;
  for (const auto& item : arr) {
    if (!first) out += " | ";
    first = false;
    if (is_primitive(item)) {
      out += primitive_to_text(item);
    } else if (item.is_array()) {
      out += "[" + render_inline_list(item) + "]";
    } else if (item.is_object()) {
      std::string inner;
      bool first_kv = true;
      for (const auto& [k, v] : item.items()) {
        if (!first_kv) inner.push_back(';');
        first_kv = false;
        inner += k;
        inner += ":";
        inner += is_primitive(v) ? primitive_to_text(v) : " ...";
      }
      out += "{" + inner + "}";
    }
  }
  return out;
}

void render_object_contents(const Json& obj, int level, int root_depth, bool omit_section_leaf_keys,
                            std::vector<std::string>& lines);

void render_value(const std::string* key, const Json& value, int level, int root_depth, bool omit_section_leaf_keys,
                  std::vector<std::string>& lines) {
  if (is_primitive(value)) {
    const std::string text = primitive_to_text(value);
    if (!key) lines.push_back(text);
    else if (omit_section_leaf_keys && root_depth == 1) lines.push_back(text);
    else lines.push_back(*key + ":" + text);
    return;
  }

  if (value.is_array()) {
    if (value.empty()) return;
    if (key) {
      if (list_is_simple(value)) {
        lines.push_back(*key + ":" + render_inline_list(value));
        return;
      }
      lines.push_back(make_heading(level, *key));
      lines.push_back("");
    }
    int idx = 1;
    for (const auto& item : value) {
      const std::string item_title = (key ? *key : std::string("item")) + std::to_string(idx++);
      if (is_primitive(item)) {
        lines.push_back(item_title + ":" + primitive_to_text(item));
      } else if (item.is_array()) {
        lines.push_back(make_heading(level + 1, item_title));
        lines.push_back("");
        render_value(nullptr, item, level + 2, root_depth + 1, omit_section_leaf_keys, lines);
      } else if (item.is_object()) {
        lines.push_back(make_heading(level + 1, item_title));
        lines.push_back("");
        render_object_contents(item, level + 2, root_depth + 1, omit_section_leaf_keys, lines);
        lines.push_back("");
      }
    }
    return;
  }

  if (value.is_object()) {
    if (key) {
      lines.push_back(make_heading(level, *key));
      lines.push_back("");
    }
    render_object_contents(value, level + (key ? 1 : 0), root_depth + (key ? 1 : 0), omit_section_leaf_keys, lines);
  }
}

void render_object_contents(const Json& obj, int level, int root_depth, bool omit_section_leaf_keys,
                            std::vector<std::string>& lines) {
  std::vector<std::pair<std::string, const Json*>> simple;
  std::vector<std::pair<std::string, const Json*>> complex;
  for (const auto& [k, v] : obj.items()) {
    if (child_is_simple_for_line(v)) simple.emplace_back(k, &v);
    else complex.emplace_back(k, &v);
  }
  simple.insert(simple.end(), complex.begin(), complex.end());

  bool first = true;
  for (const auto& [k, v] : simple) {
    if (!first && (v->is_object() || v->is_array())) {
      if (!lines.empty() && !lines.back().empty()) lines.push_back("");
    }
    render_value(&k, *v, level, root_depth, omit_section_leaf_keys, lines);
    first = false;
  }
}

std::string normalize_blank_lines(const std::vector<std::string>& lines) {
  std::vector<std::string> out;
  int blanks = 0;
  for (const std::string& line : lines) {
    if (line.empty()) {
      if (++blanks <= 1) out.push_back("");
    } else {
      blanks = 0;
      std::string trimmed = line;
      while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t' || trimmed.back() == '\r'))
        trimmed.pop_back();
      out.push_back(std::move(trimmed));
    }
  }
  while (!out.empty() && out.back().empty()) out.pop_back();
  std::string joined;
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (i > 0) joined.push_back('\n');
    joined += out[i];
  }
  if (!joined.empty()) joined.push_back('\n');
  return joined;
}

std::string figure_tag(int id) { return "<Figure " + std::to_string(id) + ">"; }

}  // namespace

std::string json_to_compact_markdown(std::string_view text, bool omit_section_leaf_keys) {
  const std::string_view trimmed = parse::trim(text);
  if (trimmed.empty() || (trimmed.front() != '{' && trimmed.front() != '[')) return std::string(text);

  const Json parsed = Json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
  if (parsed.is_discarded() || (!parsed.is_object() && !parsed.is_array())) return std::string(text);

  Json filtered;
  if (!filter_empty(parsed, filtered)) return {};

  std::vector<std::string> lines;
  if (filtered.is_object()) {
    int idx = 0;
    for (const auto& [k, v] : filtered.items()) {
      if (idx++ > 0) lines.push_back("");
      render_value(&k, v, 1, 0, omit_section_leaf_keys, lines);
    }
  } else {
    render_value(nullptr, filtered, 1, 0, omit_section_leaf_keys, lines);
  }
  return normalize_blank_lines(lines);
}

std::string ensure_figure_tokens(std::string_view prompt, std::span<const int> figure_ids) {
  if (figure_ids.empty()) return std::string(prompt);

  std::vector<int> missing;
  for (int id : figure_ids) {
    if (prompt.find(figure_tag(id)) == std::string_view::npos) missing.push_back(id);
  }
  if (missing.empty()) return std::string(prompt);

  const std::string_view trimmed = parse::trim(prompt);
  if (!trimmed.empty() && trimmed.front() == '{') {
    Json obj = Json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
    if (!obj.is_discarded() && obj.is_object()) {
      Json refs = Json::array();
      if (obj.contains("reference_layer") && obj["reference_layer"].is_array()) refs = obj["reference_layer"];
      for (int id : missing) {
        if (id == 1) refs.push_back("The first frame refers to <Figure 1>");
        else refs.push_back("Reference image " + figure_tag(id));
      }
      obj["reference_layer"] = std::move(refs);
      return obj.dump();
    }
  }

  std::string out(prompt);
  for (int id : missing) {
    if (id == 1) out += "reference_layer:The first frame refers to <Figure 1>";
    else out += "reference_layer:Reference image " + figure_tag(id);
  }
  return out;
}

std::string format_prompt(std::string_view raw_prompt, std::span<const int> figure_ids) {
  const std::string with_figs = ensure_figure_tokens(raw_prompt, figure_ids);
  return json_to_compact_markdown(with_figs, false);
}

std::vector<int> figure_ids_from_inputs(const h3_inputs& in) {
  int count = 0;
  if (in.sheets && in.sheet_count > 0) count = in.sheet_count;
  else if (in.sheet && in.sheet_width > 0 && in.sheet_height > 0) count = 1;
  std::vector<int> ids;
  ids.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) ids.push_back(i + 1);
  return ids;
}

std::vector<ByteSpan> find_figure_byte_spans(std::string_view formatted_prompt, std::span<const int> figure_ids) {
  std::vector<ByteSpan> spans;
  spans.reserve(figure_ids.size());
  for (int id : figure_ids) {
    const std::string tag = figure_tag(id);
    const std::size_t pos = formatted_prompt.find(tag);
    if (pos == std::string_view::npos) {
      spans.push_back({0, 0});
    } else {
      spans.push_back({static_cast<std::int32_t>(pos), static_cast<std::int32_t>(pos + tag.size())});
    }
  }
  return spans;
}

}  // namespace h3::magi2
