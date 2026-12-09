#include "models/common/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::text_encoder {

namespace {

#include "models/common/unicode.inc"

using detail::k_metaspace;

std::uint64_t mix64(std::uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

void append_utf8(std::uint32_t cp, std::string& out) {
  if (cp < 0x80) {
    out.push_back(char(cp));
  } else if (cp < 0x800) {
    out.push_back(char(0xC0 | (cp >> 6)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(char(0xE0 | (cp >> 12)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(char(0xF0 | (cp >> 18)));
    out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  }
}

struct Utf8Step {
  std::uint32_t cp = 0xFFFD;
  std::size_t len = 0;
};

Utf8Step decode_utf8_step(const std::uint8_t* p, std::size_t rem) noexcept {
  const std::uint8_t b0 = p[0];
  if (b0 < 0x80) return {b0, 1};
  if (b0 >= 0xC2 && b0 <= 0xDF && rem >= 2 && (p[1] & 0xC0) == 0x80) {
    return {(std::uint32_t(b0 & 0x1F) << 6) | std::uint32_t(p[1] & 0x3F), 2};
  }
  if (b0 >= 0xE0 && b0 <= 0xEF && rem >= 3 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
    const std::uint32_t cp =
        (std::uint32_t(b0 & 0x0F) << 12) | (std::uint32_t(p[1] & 0x3F) << 6) | std::uint32_t(p[2] & 0x3F);
    if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) return {cp, 3};
  }
  if (b0 >= 0xF0 && b0 <= 0xF4 && rem >= 4 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 &&
      (p[3] & 0xC0) == 0x80) {
    const std::uint32_t cp = (std::uint32_t(b0 & 0x07) << 18) | (std::uint32_t(p[1] & 0x3F) << 12) |
                             (std::uint32_t(p[2] & 0x3F) << 6) | std::uint32_t(p[3] & 0x3F);
    if (cp >= 0x10000 && cp <= 0x10FFFF) return {cp, 4};
  }
  return {};
}

using ByteSpan = std::pair<std::uint32_t, std::uint32_t>;

void decode_utf8_spans(std::string_view s, std::uint32_t base_off, std::vector<std::uint32_t>& cps,
                       std::vector<ByteSpan>& spans) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(s.data());
  const std::size_t n = s.size();
  for (std::size_t i = 0; i < n;) {
    const Utf8Step step = decode_utf8_step(p + i, n - i);
    const std::size_t adv = step.len ? step.len : 1;
    cps.push_back(step.cp);
    spans.emplace_back(base_off + static_cast<std::uint32_t>(i), base_off + static_cast<std::uint32_t>(i + adv));
    i += adv;
  }
}

template <std::size_t N>
bool in_ranges(std::uint32_t cp, const std::uint32_t (&table)[N][2]) {
  std::size_t lo = 0, hi = N;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (cp < table[mid][0]) hi = mid;
    else if (cp > table[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

bool is_letter(std::uint32_t cp) {
  if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
  return in_ranges(cp, letter_ranges);
}

bool is_number(std::uint32_t cp) {
  if (cp < 0x80) return cp >= '0' && cp <= '9';
  return in_ranges(cp, number_ranges);
}

bool is_cjk(std::uint32_t cp) noexcept {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
         (cp >= 0x20000 && cp <= 0x2FA1F);
}

bool is_space(std::uint32_t cp) {
  if (cp < 0x80) return cp == ' ' || (cp >= '\t' && cp <= '\r');
  return in_ranges(cp, space_ranges);
}

std::uint8_t combining_class(std::uint32_t cp) {
  if (cp < 0x300) return 0;
  std::size_t lo = 0, hi = std::size(combining_ranges);
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (cp < combining_ranges[mid][0]) hi = mid;
    else if (cp > combining_ranges[mid][1]) lo = mid + 1;
    else return std::uint8_t(combining_ranges[mid][2]);
  }
  return 0;
}

void decompose_cp(std::uint32_t cp, std::vector<std::uint32_t>& out) {
  if (cp >= 0xAC00 && cp <= 0xD7A3) {
    const std::uint32_t s = cp - 0xAC00;
    out.push_back(0x1100 + s / 588);
    out.push_back(0x1161 + (s % 588) / 28);
    if (const std::uint32_t t = s % 28; t > 0) out.push_back(0x11A7 + t);
    return;
  }
  if (cp >= 0x80) {
    std::size_t lo = 0, hi = std::size(decomposition_index);
    while (lo < hi) {
      const std::size_t mid = lo + (hi - lo) / 2;
      if (cp < decomposition_index[mid][0]) hi = mid;
      else if (cp > decomposition_index[mid][0]) lo = mid + 1;
      else {
        const std::uint32_t off = decomposition_index[mid][1], len = decomposition_index[mid][2];
        for (std::uint32_t k = 0; k < len; ++k) out.push_back(decomposition_pool[off + k]);
        return;
      }
    }
  }
  out.push_back(cp);
}

std::optional<std::uint32_t> compose_pair(std::uint32_t a, std::uint32_t b) {
  if (a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175) {
    return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
  }
  if (a >= 0xAC00 && a <= 0xD7A3 && ((a - 0xAC00) % 28) == 0 && b >= 0x11A8 && b <= 0x11C2) {
    return a + (b - 0x11A7);
  }
  const std::uint64_t key = (std::uint64_t(a) << 32) | b;
  std::size_t lo = 0, hi = std::size(composition_pairs);
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    const std::uint64_t cur = (std::uint64_t(composition_pairs[mid][0]) << 32) | composition_pairs[mid][1];
    if (key < cur) hi = mid;
    else if (key > cur) lo = mid + 1;
    else return composition_pairs[mid][2];
  }
  return std::nullopt;
}

void nfc_with_spans(std::string_view piece, std::uint32_t base_off, std::vector<std::uint32_t>& out_cps,
                    std::vector<ByteSpan>& out_spans) {
  bool is_ascii = true;
  for (unsigned char c : piece) {
    if (c >= 0x80) {
      is_ascii = false;
      break;
    }
  }
  out_cps.reserve(piece.size());
  out_spans.reserve(piece.size());
  if (is_ascii) {
    for (std::size_t i = 0; i < piece.size(); ++i) {
      out_cps.push_back(static_cast<unsigned char>(piece[i]));
      out_spans.emplace_back(base_off + static_cast<std::uint32_t>(i), base_off + static_cast<std::uint32_t>(i + 1));
    }
    return;
  }

  std::vector<std::uint32_t> raw_cps, nfd_cps, tmp;
  std::vector<ByteSpan> raw_spans, nfd_spans;
  raw_cps.reserve(piece.size());
  raw_spans.reserve(piece.size());
  decode_utf8_spans(piece, base_off, raw_cps, raw_spans);
  nfd_cps.reserve(raw_cps.size() * 2);
  nfd_spans.reserve(raw_cps.size() * 2);
  for (std::size_t k = 0; k < raw_cps.size(); ++k) {
    tmp.clear();
    decompose_cp(raw_cps[k], tmp);
    for (std::uint32_t dcp : tmp) {
      nfd_cps.push_back(dcp);
      nfd_spans.push_back(raw_spans[k]);
    }
  }

  for (std::size_t i = 0; i < nfd_cps.size();) {
    if (combining_class(nfd_cps[i]) == 0) {
      ++i;
      continue;
    }
    std::size_t j = i + 1;
    while (j < nfd_cps.size() && combining_class(nfd_cps[j]) > 0) ++j;
    for (std::size_t a = i + 1; a < j; ++a) {
      const std::uint32_t cur = nfd_cps[a];
      const ByteSpan cur_sp = nfd_spans[a];
      const std::uint8_t cur_ccc = combining_class(cur);
      std::size_t b = a;
      while (b > i && combining_class(nfd_cps[b - 1]) > cur_ccc) {
        nfd_cps[b] = nfd_cps[b - 1];
        nfd_spans[b] = nfd_spans[b - 1];
        --b;
      }
      nfd_cps[b] = cur;
      nfd_spans[b] = cur_sp;
    }
    i = j;
  }

  std::size_t starter_idx = std::size_t(-1);
  std::uint8_t last_ccc = 0;
  for (std::size_t k = 0; k < nfd_cps.size(); ++k) {
    const std::uint32_t cp = nfd_cps[k];
    const ByteSpan sp = nfd_spans[k];
    const std::uint8_t ccc = combining_class(cp);
    if (starter_idx != std::size_t(-1) && (last_ccc == 0 || last_ccc < ccc)) {
      if (const auto composed = compose_pair(out_cps[starter_idx], cp)) {
        out_cps[starter_idx] = *composed;
        out_spans[starter_idx].first = std::min(out_spans[starter_idx].first, sp.first);
        out_spans[starter_idx].second = std::max(out_spans[starter_idx].second, sp.second);
        continue;
      }
    }
    if (ccc == 0) {
      starter_idx = out_cps.size();
      last_ccc = 0;
    } else {
      last_ccc = ccc;
    }
    out_cps.push_back(cp);
    out_spans.push_back(sp);
  }
}

struct ByteUtf8Table {
  std::array<std::array<char, 2>, 256> bytes{};
  std::array<std::uint8_t, 256> len{};
};

constexpr ByteUtf8Table make_byte_table() {
  ByteUtf8Table t{};
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const std::uint32_t cp = direct ? std::uint32_t(b) : std::uint32_t(256 + extra++);
    if (cp < 0x80) {
      t.bytes[b][0] = char(cp);
      t.len[b] = 1;
    } else {
      t.bytes[b][0] = char(0xC0 | (cp >> 6));
      t.bytes[b][1] = char(0x80 | (cp & 0x3F));
      t.len[b] = 2;
    }
  }
  return t;
}

inline constexpr ByteUtf8Table k_byte_table = make_byte_table();

std::uint32_t ascii_lower(std::uint32_t cp) { return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp; }

template <class Emit>
void pretokenize(std::span<const std::uint32_t> cps, bool isolate_cjk, Emit&& emit) {
  const std::size_t n = cps.size();
  const auto is_word_letter = [&](std::uint32_t cp) { return is_letter(cp) && !(isolate_cjk && is_cjk(cp)); };
  std::size_t i = 0;
  while (i < n) {
    if (isolate_cjk && is_cjk(cps[i])) {
      emit(i, std::size_t(1));
      ++i;
      continue;
    }

    if (cps[i] == '\'' && i + 1 < n) {
      const std::uint32_t c1 = ascii_lower(cps[i + 1]);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        emit(i, std::size_t(2));
        i += 2;
        continue;
      }
      if (i + 2 < n) {
        const std::uint32_t c2 = ascii_lower(cps[i + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          emit(i, std::size_t(3));
          i += 3;
          continue;
        }
      }
    }

    if (is_word_letter(cps[i])) {
      std::size_t j = i + 1;
      while (j < n && is_word_letter(cps[j])) ++j;
      emit(i, j - i);
      i = j;
      continue;
    }
    if (cps[i] != '\r' && cps[i] != '\n' && !is_number(cps[i]) && i + 1 < n && is_word_letter(cps[i + 1])) {
      std::size_t j = i + 2;
      while (j < n && is_word_letter(cps[j])) ++j;
      emit(i, j - i);
      i = j;
      continue;
    }

    if (is_number(cps[i])) {
      emit(i, std::size_t(1));
      ++i;
      continue;
    }

    const auto is_punct = [](std::uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); };
    if (is_punct(cps[i]) || (cps[i] == ' ' && i + 1 < n && is_punct(cps[i + 1]))) {
      std::size_t j = (cps[i] == ' ') ? i + 2 : i + 1;
      while (j < n && is_punct(cps[j])) ++j;
      while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
      emit(i, j - i);
      i = j;
      continue;
    }

    std::size_t k = i;
    std::size_t last_nl = std::size_t(-1);
    while (k < n && is_space(cps[k])) {
      if (cps[k] == '\r' || cps[k] == '\n') last_nl = k;
      ++k;
    }

    if (last_nl != std::size_t(-1)) {
      emit(i, last_nl + 1 - i);
      i = last_nl + 1;
      continue;
    }

    if (k == n) {
      emit(i, k - i);
      i = k;
      continue;
    }
    if (k - i > 1) {
      emit(i, k - 1 - i);
      i = k - 1;
      continue;
    }

    emit(i, k - i);
    i = k;
  }
}

struct BpeNode {
  std::int32_t symbol = -1;
  std::int32_t previous = -1;
  std::int32_t next = -1;
  std::uint32_t generation = 0;
  std::uint32_t byte_begin = 0;
  std::uint32_t byte_end = 0;
  bool live = true;
};

struct BpeCandidate {
  std::int32_t rank = 0;
  std::int32_t left = -1;
  std::int32_t right = -1;
  std::int32_t result = -1;
  std::uint32_t left_generation = 0;
  std::uint32_t right_generation = 0;
};

struct LaterBpeCandidate {
  bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
    if (lhs.rank != rhs.rank) return lhs.rank > rhs.rank;
    return lhs.left > rhs.left;
  }
};

}  // namespace

void BpeMergeTable::reset(std::size_t rule_count) {
  std::size_t cap = 2;
  const std::size_t target = std::max<std::size_t>(2, rule_count * 2U + 1U);
  while (cap < target) cap <<= 1U;
  slots_.assign(cap, Entry{});
  mask_ = cap - 1U;
}

bool BpeMergeTable::insert(std::uint64_t key, std::int32_t rank, std::int32_t result) {
  if (result < 0) return false;
  std::size_t idx = static_cast<std::size_t>(mix64(key)) & mask_;
  while (slots_[idx].result >= 0) {
    if (slots_[idx].key == key) return false;
    idx = (idx + 1U) & mask_;
  }
  slots_[idx] = Entry{key, rank, result};
  return true;
}

const BpeMergeTable::Entry* BpeMergeTable::find(std::uint64_t key) const noexcept {
  std::size_t idx = static_cast<std::size_t>(mix64(key)) & mask_;
  while (true) {
    const Entry& e = slots_[idx];
    if (e.result < 0) return nullptr;
    if (e.key == key) return &e;
    idx = (idx + 1U) & mask_;
  }
}

void Tokenizer::populate_byte_ids() {
  byte_ids_.fill(-1);
  if (config_.pre_tokenizer == PreTokenizer::gpt2_bpe) {
    for (int b = 0; b < 256; ++b) {
      const std::string_view sym(k_byte_table.bytes[b].data(), k_byte_table.len[b]);
      if (const auto it = vocab_.find(sym); it != vocab_.end()) byte_ids_[static_cast<std::size_t>(b)] = it->second;
    }
    return;
  }
  if (config_.byte_fallback) {
    char buf[8];
    for (int b = 0; b < 256; ++b) {
      std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
      if (const auto it = vocab_.find(std::string_view(buf, 6)); it != vocab_.end()) {
        byte_ids_[static_cast<std::size_t>(b)] = it->second;
      }
    }
  }
}

void Tokenizer::merge_symbol_spans(std::span<const TokenSpan> symbols, std::vector<TokenSpan>& out) const {
  const std::size_t n = symbols.size();
  if (n == 0) return;
  if (n == 1) {
    out.push_back(symbols[0]);
    return;
  }
  if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::runtime_error("tokenizer: piece exceeds int32 symbol limit");
  }

  std::vector<BpeNode> nodes(n);
  for (std::size_t i = 0; i < n; ++i) {
    nodes[i] = BpeNode{
        .symbol = symbols[i].id,
        .previous = static_cast<std::int32_t>(i) - 1,
        .next = (i + 1 == n) ? -1 : static_cast<std::int32_t>(i + 1),
        .byte_begin = symbols[i].byte_begin,
        .byte_end = symbols[i].byte_end,
    };
  }

  std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, LaterBpeCandidate> pq;
  const auto push = [&](std::int32_t left) {
    if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) return;
    const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
    if (right < 0) return;
    const auto* rule = merges_.find(
        BpeMergeTable::pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                nodes[static_cast<std::size_t>(right)].symbol));
    if (!rule) return;
    pq.push(BpeCandidate{rule->rank, left, right, rule->result,
                         nodes[static_cast<std::size_t>(left)].generation,
                         nodes[static_cast<std::size_t>(right)].generation});
  };
  for (std::size_t i = 0; i + 1 < n; ++i) push(static_cast<std::int32_t>(i));

  while (!pq.empty()) {
    const BpeCandidate c = pq.top();
    pq.pop();
    BpeNode& left = nodes[static_cast<std::size_t>(c.left)];
    BpeNode& right = nodes[static_cast<std::size_t>(c.right)];
    if (!left.live || !right.live || left.next != c.right ||
        left.generation != c.left_generation || right.generation != c.right_generation) {
      continue;
    }
    left.symbol = c.result;
    ++left.generation;
    left.byte_end = std::max(left.byte_end, right.byte_end);
    left.next = right.next;
    right.live = false;
    ++right.generation;
    if (left.next >= 0) nodes[static_cast<std::size_t>(left.next)].previous = c.left;
    push(left.previous);
    push(c.left);
  }

  for (std::int32_t i = 0; i >= 0; i = nodes[static_cast<std::size_t>(i)].next) {
    const BpeNode& node = nodes[static_cast<std::size_t>(i)];
    out.push_back(TokenSpan{node.symbol, node.byte_begin, node.byte_end});
  }
}

void Tokenizer::encode_gpt2_piece_spans(std::span<const std::uint32_t> cps,
                                        std::span<const ByteSpan> cp_spans, std::vector<TokenSpan>& out) const {
  if (cps.empty()) return;
  std::string utf8;
  utf8.reserve(cps.size() * 2);
  std::vector<ByteSpan> byte_spans;
  byte_spans.reserve(cps.size() * 2);
  for (std::size_t k = 0; k < cps.size(); ++k) {
    const std::size_t before = utf8.size();
    append_utf8(cps[k], utf8);
    const std::size_t len = utf8.size() - before;
    const ByteSpan sp = cp_spans[k];
    if (len == static_cast<std::size_t>(sp.second - sp.first)) {
      for (std::size_t j = 0; j < len; ++j)
        byte_spans.emplace_back(sp.first + static_cast<std::uint32_t>(j),
                                sp.first + static_cast<std::uint32_t>(j + 1));
    } else {
      for (std::size_t j = 0; j < len; ++j) byte_spans.push_back(sp);
    }
  }

  if (ignore_merges_) {
    std::string mapped;
    mapped.reserve(utf8.size() * 2);
    for (unsigned char b : utf8) mapped.append(k_byte_table.bytes[b].data(), k_byte_table.len[b]);
    if (const auto it = vocab_.find(std::string_view(mapped)); it != vocab_.end()) {
      out.push_back(TokenSpan{it->second, cp_spans.front().first, cp_spans.back().second});
      return;
    }
  }

  std::vector<TokenSpan> symbols;
  symbols.reserve(utf8.size());
  for (std::size_t k = 0; k < utf8.size(); ++k) {
    const std::int32_t id = byte_ids_[static_cast<unsigned char>(utf8[k])];
    if (id < 0) throw std::runtime_error("tokenizer: GPT-2 byte token missing from vocab");
    symbols.push_back(TokenSpan{id, byte_spans[k].first, byte_spans[k].second});
  }
  merge_symbol_spans(symbols, out);
}

void Tokenizer::encode_sp_piece_spans(std::string_view piece, std::span<const ByteSpan> byte_spans,
                                      std::vector<TokenSpan>& out) const {
  if (piece.empty()) return;
  if (ignore_merges_) {
    if (const auto it = vocab_.find(piece); it != vocab_.end()) {
      out.push_back(TokenSpan{it->second, byte_spans.front().first, byte_spans.back().second});
      return;
    }
  }

  std::vector<TokenSpan> symbols;
  symbols.reserve(piece.size());
  const auto push_unk = [&](ByteSpan sp) {
    if (!unk_id_) throw std::runtime_error("tokenizer: unknown symbol with no unk_token");
    if (fuse_unk_ && !symbols.empty() && symbols.back().id == *unk_id_) {
      symbols.back().byte_end = std::max(symbols.back().byte_end, sp.second);
    } else {
      symbols.push_back(TokenSpan{*unk_id_, sp.first, sp.second});
    }
  };
  const auto push_byte = [&](std::uint8_t b, ByteSpan sp) {
    if (config_.byte_fallback && byte_ids_[b] >= 0) symbols.push_back(TokenSpan{byte_ids_[b], sp.first, sp.second});
    else push_unk(sp);
  };

  const auto* p = reinterpret_cast<const std::uint8_t*>(piece.data());
  const std::size_t n = piece.size();
  for (std::size_t i = 0; i < n;) {
    const std::size_t clen = decode_utf8_step(p + i, n - i).len;
    if (clen > 0) {
      const ByteSpan sp{byte_spans[i].first, byte_spans[i + clen - 1].second};
      if (const auto it = vocab_.find(piece.substr(i, clen)); it != vocab_.end()) {
        symbols.push_back(TokenSpan{it->second, sp.first, sp.second});
      } else if (config_.byte_fallback) {
        for (std::size_t k = 0; k < clen; ++k) push_byte(p[i + k], byte_spans[i + k]);
      } else {
        push_unk(sp);
      }
      i += clen;
    } else {
      push_byte(p[i], byte_spans[i]);
      ++i;
    }
  }
  merge_symbol_spans(symbols, out);
}

void Tokenizer::encode_chunk_spans(std::string_view chunk, std::uint32_t base_offset, bool is_first_chunk,
                                   std::vector<TokenSpan>& out) const {
  if (chunk.empty()) return;
  if (config_.pre_tokenizer == PreTokenizer::gpt2_bpe) {
    std::vector<std::uint32_t> cps;
    std::vector<ByteSpan> cp_spans;
    if (apply_nfc_) {
      nfc_with_spans(chunk, base_offset, cps, cp_spans);
    } else {
      cps.reserve(chunk.size());
      cp_spans.reserve(chunk.size());
      decode_utf8_spans(chunk, base_offset, cps, cp_spans);
    }
    pretokenize(cps, config_.isolate_cjk, [&](std::size_t beg, std::size_t len) {
      encode_gpt2_piece_spans(std::span<const std::uint32_t>(cps).subspan(beg, len),
                              std::span<const ByteSpan>(cp_spans).subspan(beg, len), out);
    });
    return;
  }

  std::string nfc_buf;
  std::vector<ByteSpan> src_spans;
  std::string_view src = chunk;
  if (apply_nfc_) {
    std::vector<std::uint32_t> cps;
    std::vector<ByteSpan> cp_spans;
    nfc_with_spans(chunk, base_offset, cps, cp_spans);
    nfc_buf.reserve(chunk.size());
    src_spans.reserve(chunk.size());
    for (std::size_t k = 0; k < cps.size(); ++k) {
      const std::size_t before = nfc_buf.size();
      append_utf8(cps[k], nfc_buf);
      const std::size_t len = nfc_buf.size() - before;
      const ByteSpan sp = cp_spans[k];
      if (len == static_cast<std::size_t>(sp.second - sp.first)) {
        for (std::size_t j = 0; j < len; ++j)
          src_spans.emplace_back(sp.first + static_cast<std::uint32_t>(j),
                                 sp.first + static_cast<std::uint32_t>(j + 1));
      } else {
        for (std::size_t j = 0; j < len; ++j) src_spans.push_back(sp);
      }
    }
    src = nfc_buf;
  } else {
    src_spans.reserve(chunk.size());
    for (std::size_t k = 0; k < chunk.size(); ++k)
      src_spans.emplace_back(base_offset + static_cast<std::uint32_t>(k),
                             base_offset + static_cast<std::uint32_t>(k + 1));
  }

  const bool prepend = prepend_metaspace_ == PrependMetaspace::always ||
                       (prepend_metaspace_ == PrependMetaspace::first && is_first_chunk);
  if (!prepend && !replace_space_with_metaspace_) {
    encode_sp_piece_spans(src, src_spans, out);
    return;
  }

  std::string normalized;
  std::vector<ByteSpan> norm_spans;
  const std::size_t extra = prepend ? k_metaspace.size() : 0;
  normalized.reserve(src.size() + extra);
  norm_spans.reserve(src.size() + extra);
  if (prepend) {
    normalized.append(k_metaspace);
    for (std::size_t j = 0; j < k_metaspace.size(); ++j) norm_spans.emplace_back(base_offset, base_offset);
  }
  if (replace_space_with_metaspace_) {
    for (std::size_t k = 0; k < src.size(); ++k) {
      if (src[k] == ' ') {
        normalized.append(k_metaspace);
        for (std::size_t j = 0; j < k_metaspace.size(); ++j) norm_spans.push_back(src_spans[k]);
      } else {
        normalized.push_back(src[k]);
        norm_spans.push_back(src_spans[k]);
      }
    }
  } else {
    normalized.append(src);
    norm_spans.insert(norm_spans.end(), src_spans.begin(), src_spans.end());
  }
  encode_sp_piece_spans(normalized, norm_spans, out);
}

std::vector<TokenSpan> Tokenizer::encode_with_offsets(std::string_view text, std::size_t max_tokens) const {
  if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
    throw std::runtime_error("tokenizer: input exceeds uint32 byte offset limit");
  std::vector<TokenSpan> out;
  out.reserve(text.size() / 3 + 2);
  if (config_.add_bos_token && config_.bos_id) out.push_back(TokenSpan{*config_.bos_id, 0u, 0u});

  if (!text.empty()) {
    std::size_t chunk_start = 0;
    std::size_t i = 0;
    while (i < text.size()) {
      const auto& cands = added_by_first_[static_cast<unsigned char>(text[i])];
      if (!cands.empty()) {
        const std::string_view rest = text.substr(i);
        const std::pair<std::string, std::int32_t>* hit = nullptr;
        for (std::size_t idx : cands) {
          if (rest.starts_with(added_[idx].first)) {
            hit = &added_[idx];
            break;
          }
        }
        if (hit) {
          encode_chunk_spans(text.substr(chunk_start, i - chunk_start), static_cast<std::uint32_t>(chunk_start),
                             chunk_start == 0, out);
          const auto tok_beg = static_cast<std::uint32_t>(i);
          const auto tok_end = static_cast<std::uint32_t>(i + hit->first.size());
          out.push_back(TokenSpan{hit->second, tok_beg, tok_end});
          i += hit->first.size();
          chunk_start = i;
          continue;
        }
      }
      ++i;
    }
    encode_chunk_spans(text.substr(chunk_start), static_cast<std::uint32_t>(chunk_start), chunk_start == 0, out);
  }

  if (max_tokens > 0 && out.size() > max_tokens) out.resize(max_tokens);
  return out;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
  const std::vector<TokenSpan> spans = encode_with_offsets(text, max_tokens);
  std::vector<std::int32_t> out;
  out.reserve(spans.size());
  for (const TokenSpan& s : spans) out.push_back(s.id);
  return out;
}

std::optional<std::int32_t> Tokenizer::find_special_id(std::string_view token) const {
  for (const auto& [tok, id] : added_) {
    if (tok == token) return id;
  }
  if (const auto it = vocab_.find(token); it != vocab_.end()) return it->second;
  return std::nullopt;
}

std::int32_t Tokenizer::special_id(std::string_view token) const {
  const auto id = find_special_id(token);
  if (!id) throw std::runtime_error("tokenizer: missing special token " + std::string(token));
  return *id;
}

}  // namespace h3::text_encoder
