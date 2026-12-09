#pragma once

#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace h3::model {

class EmbedTable {
 public:
  EmbedTable() = default;
  EmbedTable(const Safetensors& st, std::string_view key_prefix);
  ~EmbedTable() = default;
  EmbedTable(const EmbedTable&) = delete;
  EmbedTable& operator=(const EmbedTable&) = delete;
  EmbedTable(EmbedTable&&) noexcept = default;
  EmbedTable& operator=(EmbedTable&&) noexcept = default;

  int vocab_size() const noexcept { return vocab_rows_; }
  int hidden_size() const noexcept { return hidden_; }
  Dtype dtype() const noexcept { return dtype_; }
  bool empty() const noexcept { return vocab_rows_ == 0; }
  const std::filesystem::path& shard_path() const noexcept { return shard_path_; }

  void lookup_host(std::span<const std::int32_t> token_ids, __nv_bfloat16* dst_host) const;
  std::vector<__nv_bfloat16> lookup_host(std::span<const std::int32_t> token_ids) const;
  void lookup_to_device(std::span<const std::int32_t> token_ids, __nv_bfloat16* dst_dev,
                        PinnedUploader& uploader, cudaStream_t stream) const;

 private:
  std::filesystem::path shard_path_;
  std::size_t offset_bytes_ = 0;
  int vocab_rows_ = 0;
  int hidden_ = 0;
  Dtype dtype_ = Dtype::bf16;
  std::vector<float> row_scales_;
};

}
