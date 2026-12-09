#include "models/common/embed_table.h"

#include "core/cast.cuh"
#include "core/check.h"

#include <cuda_fp16.h>

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::model {
namespace {

std::size_t elem_size_of(Dtype dtype) {
  switch (dtype) {
    case Dtype::bf16: return sizeof(__nv_bfloat16);
    case Dtype::f16: return sizeof(__half);
    case Dtype::f32: return sizeof(float);
    case Dtype::i8: return sizeof(std::int8_t);
    default: throw std::runtime_error(std::string("embed_table: unsupported dtype ") + dtype_name(dtype));
  }
}

std::string strip_weight_suffix(std::string_view key_prefix) {
  constexpr std::string_view k_suffix = ".weight";
  if (key_prefix.ends_with(k_suffix)) key_prefix.remove_suffix(k_suffix.size());
  while (!key_prefix.empty() && key_prefix.back() == '.') key_prefix.remove_suffix(1);
  return std::string(key_prefix);
}

}

EmbedTable::EmbedTable(const Safetensors& st, std::string_view key_prefix) {
  const std::string base = strip_weight_suffix(key_prefix);
  const std::string weight_key = base + ".weight";
  const TensorView& tv = st.at(weight_key);
  H3_CHECK(tv.shape.size() == 2, "embed_table: weight must be rank 2");
  H3_CHECK(tv.shape[0] > 0 && tv.shape[0] <= std::numeric_limits<int>::max(), "embed_table: invalid vocab_size");
  H3_CHECK(tv.shape[1] > 0 && tv.shape[1] <= std::numeric_limits<int>::max(), "embed_table: invalid hidden_size");
  const std::size_t elem_bytes = elem_size_of(tv.dtype);
  const ByteSource slice = st.slice(tv);
  H3_CHECK(slice.file != nullptr, "embed_table: weight tensor has no backing shard file");

  vocab_rows_ = static_cast<int>(tv.shape[0]);
  hidden_ = static_cast<int>(tv.shape[1]);
  dtype_ = tv.dtype;
  shard_path_ = slice.file->path();
  offset_bytes_ = slice.offset_bytes;
  H3_CHECK(tv.bytes == std::size_t(vocab_rows_) * std::size_t(hidden_) * elem_bytes,
           "embed_table: weight byte size mismatch");

  if (dtype_ == Dtype::i8) {
    std::string scale_key = base + ".weight_scale";
    if (!st.has(scale_key)) scale_key = base + ".scales";
    H3_CHECK(st.has(scale_key), "embed_table: int8 weight requires weight_scale");
    const TensorView& sv = st.at(scale_key);
    const bool valid_1d = sv.shape.size() == 1 && sv.shape[0] == vocab_rows_;
    const bool valid_2d = sv.shape.size() == 2 && sv.shape[0] == vocab_rows_ && sv.shape[1] == 1;
    H3_CHECK(valid_1d || valid_2d, "embed_table: int8 scale must be per-row [vocab_size] or [vocab_size, 1]");
    row_scales_.resize(static_cast<std::size_t>(vocab_rows_));
    read_into(st, scale_key, row_scales_.data(), row_scales_.size());
  }
}

void EmbedTable::lookup_host(std::span<const std::int32_t> token_ids, __nv_bfloat16* dst_host) const {
  if (token_ids.empty()) return;
  H3_CHECK(!empty(), "embed_table: lookup on empty table");
  H3_CHECK(dst_host != nullptr, "embed_table: null dst_host");

  std::ifstream in(shard_path_, std::ios::binary);
  if (!in) throw std::runtime_error("embed_table: cannot open " + shard_path_.string());

  const std::size_t elem_bytes = elem_size_of(dtype_);
  const std::size_t row_bytes = std::size_t(hidden_) * elem_bytes;
  std::vector<std::byte> scratch(dtype_ == Dtype::bf16 ? 0 : row_bytes);

  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    const std::int32_t id = token_ids[i];
    if (id < 0 || id >= vocab_rows_) throw std::out_of_range("embed_table: token id out of range");
    const std::uint64_t pos =
        static_cast<std::uint64_t>(offset_bytes_) + static_cast<std::uint64_t>(id) * row_bytes;
    __nv_bfloat16* dst = dst_host + i * std::size_t(hidden_);
    in.seekg(static_cast<std::streamoff>(pos));
    if (dtype_ == Dtype::bf16) {
      in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(row_bytes));
      if (!in) throw std::runtime_error("embed_table: failed reading bf16 row");
      continue;
    }
    in.read(reinterpret_cast<char*>(scratch.data()), static_cast<std::streamsize>(row_bytes));
    if (!in) throw std::runtime_error("embed_table: failed reading row");
    if (dtype_ == Dtype::f16) {
      const auto* src = reinterpret_cast<const __half*>(scratch.data());
      for (int c = 0; c < hidden_; ++c) dst[c] = from_f32<__nv_bfloat16>(to_f32(src[c]));
    } else if (dtype_ == Dtype::f32) {
      const auto* src = reinterpret_cast<const float*>(scratch.data());
      for (int c = 0; c < hidden_; ++c) dst[c] = from_f32<__nv_bfloat16>(src[c]);
    } else {
      const auto* src = reinterpret_cast<const std::int8_t*>(scratch.data());
      const float scale = row_scales_[static_cast<std::size_t>(id)];
      for (int c = 0; c < hidden_; ++c) dst[c] = from_f32<__nv_bfloat16>(float(src[c]) * scale);
    }
  }
}

std::vector<__nv_bfloat16> EmbedTable::lookup_host(std::span<const std::int32_t> token_ids) const {
  if (token_ids.empty()) return {};
  H3_CHECK(!empty(), "embed_table: lookup on empty table");
  std::vector<__nv_bfloat16> out(token_ids.size() * std::size_t(hidden_));
  lookup_host(token_ids, out.data());
  return out;
}

void EmbedTable::lookup_to_device(std::span<const std::int32_t> token_ids, __nv_bfloat16* dst_dev,
                                  PinnedUploader& uploader, cudaStream_t stream) const {
  if (token_ids.empty()) return;
  H3_CHECK(dst_dev != nullptr, "embed_table: null dst_dev");
  const std::vector<__nv_bfloat16> host = lookup_host(token_ids);
  uploader.upload(dst_dev, host.data(), host.size() * sizeof(__nv_bfloat16), stream);
}

}
