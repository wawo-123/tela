#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::text_encoder {

enum class PreTokenizer : std::uint8_t { gpt2_bpe, sentencepiece_bpe };
enum class PrependMetaspace : std::uint8_t { never, first, always };

struct TokenizerConfig {
  PreTokenizer pre_tokenizer = PreTokenizer::gpt2_bpe;
  bool byte_fallback = false;
  bool add_bos_token = false;
  bool isolate_cjk = false;
  std::optional<std::int32_t> bos_id;
  std::optional<std::int32_t> eos_id;
};

struct TokenSpan {
  std::int32_t id = 0;
  std::uint32_t byte_begin = 0;
  std::uint32_t byte_end = 0;
};

struct StringViewHash {
  using is_transparent = void;
  std::size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
  std::size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
  std::size_t operator()(const char* s) const noexcept { return std::hash<std::string_view>{}(s); }
};

class BpeMergeTable {
 public:
  struct Entry {
    std::uint64_t key = 0;
    std::int32_t rank = 0;
    std::int32_t result = -1;
  };

  static std::uint64_t pair_key(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
  }

  void reset(std::size_t rule_count);
  bool insert(std::uint64_t key, std::int32_t rank, std::int32_t result);
  const Entry* find(std::uint64_t key) const noexcept;

 private:
  std::vector<Entry> slots_ = std::vector<Entry>(2);
  std::size_t mask_ = 1;
};

class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& path,
                     std::span<const std::pair<std::string_view, std::int32_t>> extra_added = {});
  std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens = 0) const;
  std::vector<TokenSpan> encode_with_offsets(std::string_view text, std::size_t max_tokens = 0) const;
  std::optional<std::int32_t> find_special_id(std::string_view token) const;
  std::int32_t special_id(std::string_view token) const;
  const TokenizerConfig& config() const noexcept { return config_; }

 private:
  using VocabMap = std::unordered_map<std::string, std::int32_t, StringViewHash, std::equal_to<>>;

  void load_json(const std::filesystem::path& json_path, const std::filesystem::path& cfg_dir,
                 std::span<const std::pair<std::string_view, std::int32_t>> extra_added);
  void load_legacy(const std::filesystem::path& dir,
                   std::span<const std::pair<std::string_view, std::int32_t>> extra_added);
  void finalize_added(std::unordered_map<std::string, std::int32_t>& added_map,
                      std::span<const std::pair<std::string_view, std::int32_t>> extra_added);
  void populate_byte_ids();
  void encode_chunk_spans(std::string_view chunk, std::uint32_t base_offset, bool is_first_chunk,
                          std::vector<TokenSpan>& out) const;
  void encode_gpt2_piece_spans(std::span<const std::uint32_t> cps,
                               std::span<const std::pair<std::uint32_t, std::uint32_t>> cp_spans,
                               std::vector<TokenSpan>& out) const;
  void encode_sp_piece_spans(std::string_view piece,
                             std::span<const std::pair<std::uint32_t, std::uint32_t>> byte_spans,
                             std::vector<TokenSpan>& out) const;
  void merge_symbol_spans(std::span<const TokenSpan> symbols, std::vector<TokenSpan>& out) const;

  TokenizerConfig config_{};
  VocabMap vocab_;
  BpeMergeTable merges_;
  std::array<std::int32_t, 256> byte_ids_{};
  std::vector<std::pair<std::string, std::int32_t>> added_;
  std::array<std::vector<std::size_t>, 256> added_by_first_{};
  std::optional<std::int32_t> unk_id_;
  bool replace_space_with_metaspace_ = false;
  PrependMetaspace prepend_metaspace_ = PrependMetaspace::never;
  bool apply_nfc_ = false;
  bool fuse_unk_ = false;
  bool ignore_merges_ = false;
};

namespace detail {
inline constexpr std::string_view k_metaspace = "\xE2\x96\x81";
}

}
