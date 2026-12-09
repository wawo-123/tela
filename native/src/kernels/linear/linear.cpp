#include "kernels/linear/linear.h"

#include "core/math.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <atomic>
#include <stdexcept>

namespace h3::linear {
namespace {

[[noreturn]] inline void unreachable() {
#if defined(_MSC_VER)
  __assume(0);
#else
  __builtin_unreachable();
#endif
}

enum class Kind : std::uint8_t { bf16, int8, int4, w4a8, nvfp4 };

constexpr Kind kind_of(Format format, Path path) {
  switch (format) {
    case Format::bf16: return Kind::bf16;
    case Format::int8: return Kind::int8;
    case Format::int4: return path == Path::w4a8 ? Kind::w4a8 : Kind::int4;
    case Format::nvfp4: return Kind::nvfp4;
  }
  unreachable();
}

}

std::size_t weight_bytes(Format format, int rows, int cols) {
  const std::size_t codes = std::size_t(rows) * cols;
  switch (format) {
    case Format::int8: return round_up(codes, 256) + round_up(std::size_t(rows) * sizeof(float), 256);
    case Format::bf16: return codes * sizeof(__nv_bfloat16);
    case Format::int4: return int4::weight_bytes(rows, cols, int4::default_rank, int4::default_group_size);
    case Format::nvfp4: return nvfp4::weight_bytes(rows, cols);
  }
  unreachable();
}

Weight slice_rows(const Weight& w, Format format, int row_begin, int count) {
  if (row_begin < 0 || count <= 0 || row_begin + count > w.rows || (row_begin % 128) != 0 || (count % 128) != 0)
    throw std::invalid_argument("linear::slice_rows: invalid row slice");
  Weight out = w;
  out.rows = count;
  if (w.bias) out.bias = w.bias + row_begin;
  if (w.codes) {
    const std::size_t row_bytes = format == Format::bf16 ? std::size_t(w.cols) * 2
                                  : format == Format::int8 ? std::size_t(w.cols)
                                                           : std::size_t(w.cols / 2);
    out.codes = static_cast<std::byte*>(w.codes) + std::size_t(row_begin) * row_bytes;
  }
  if (format == Format::int8) {
    if (w.scale) out.scale = w.scale + row_begin;
  } else if (format == Format::int4 || format == Format::nvfp4) {
    if (format == Format::int4 && w.w_scale) out.w_scale = w.w_scale + row_begin;
    if (format == Format::nvfp4 && w.block_scale)
      out.block_scale = w.block_scale + std::size_t(row_begin) * sizeof(std::uint32_t);
    if (w.lora_up && w.rank > 0) out.lora_up = w.lora_up + std::size_t(row_begin) * w.rank;
    out.scale_stride = w.scale_stride > 0 ? w.scale_stride : w.rows;
  }
  return out;
}

std::size_t coded_bytes(Format format, Input input, int rows, int cols, Path path) {
  switch (kind_of(format, path)) {
    case Kind::bf16: return bf16::coded_bytes(input, rows, cols);
    case Kind::int8: return int8::coded_bytes(input, rows, cols);
    case Kind::int4: return int4::coded_bytes(input, rows, cols);
    case Kind::w4a8: return w4a8::coded_bytes(input, rows, cols);
    case Kind::nvfp4: return nvfp4::coded_bytes(input, rows, cols, path, nvfp4::k_default_rank);
  }
  unreachable();
}

Coded quantize(Format format, Path path, Input input, const __nv_bfloat16* x, int rows, int cols, void* memory,
               cudaStream_t stream, const Weight* w) {
  switch (kind_of(format, path)) {
    case Kind::bf16: return bf16::quantize(input, x, rows, cols, memory, stream);
    case Kind::int8: return int8::quantize(input, x, rows, cols, memory, stream);
    case Kind::int4:
      if (!w) throw std::invalid_argument("int4 quantize requires Weight (for smooth_scale and lora_down)");
      return int4::quantize(input, x, rows, cols, *w, memory, stream);
    case Kind::w4a8:
      if (!w) throw std::invalid_argument("w4a8 quantize requires Weight (for smooth_scale and lora_down)");
      return w4a8::quantize(input, x, rows, cols, *w, memory, stream);
    case Kind::nvfp4:
      return w ? nvfp4::quantize(input, x, rows, cols, *w, memory, stream, path)
               : nvfp4::quantize(input, x, rows, cols, memory, stream, 0, nullptr, path);
  }
  unreachable();
}

Coded quantize_norm(Format format, Path path, const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols,
                    void* memory, cudaStream_t stream, const Weight* w, __nv_bfloat16* smooth_out) {
  switch (kind_of(format, path)) {
    case Kind::bf16:
      throw std::invalid_argument("bf16 rows have no fused norm: their plain input is a view of x, so norm::modulate writes it");
    case Kind::int8: return int8::quantize_norm(norm, x, begin, rows, cols, memory, stream);
    case Kind::int4:
      if (!w || !smooth_out) throw std::invalid_argument("int4 quantize_norm requires Weight and smooth_out scratch buffer");
      return int4::quantize_norm(norm, x, begin, rows, cols, *w, memory, smooth_out, stream);
    case Kind::w4a8:
      if (!w || !smooth_out) throw std::invalid_argument("w4a8 quantize_norm requires Weight and smooth_out scratch buffer");
      return w4a8::quantize_norm(norm, x, begin, rows, cols, *w, memory, smooth_out, stream);
    case Kind::nvfp4:
      return w ? nvfp4::quantize_norm(norm, x, begin, rows, cols, *w, memory, smooth_out, stream, path)
               : nvfp4::quantize_norm(norm, x, begin, rows, cols, memory, stream, 0, nullptr, path);
  }
  unreachable();
}

void multiply(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  switch (kind_of(format, path)) {
    case Kind::bf16: return bf16::multiply(x, w, y, stream);
    case Kind::int8: return int8::multiply(x, w, y, stream);
    case Kind::int4: return int4::multiply(x, w, y, stream);
    case Kind::w4a8: return w4a8::multiply(x, w, y, stream);
    case Kind::nvfp4: return nvfp4::multiply(x, w, y, stream, path);
  }
}

void multiply_gate(Format format, Path path, const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  switch (kind_of(format, path)) {
    case Kind::bf16: throw std::invalid_argument("bf16 multiply_gate is not supported: use multiply then norm::gate");
    case Kind::int8: return int8::multiply_gate(x, w, gate, stream);
    case Kind::int4: return int4::multiply_gate(x, w, gate, stream);
    case Kind::w4a8: return w4a8::multiply_gate(x, w, gate, stream);
    case Kind::nvfp4: return nvfp4::multiply_gate(x, w, gate, stream, path);
  }
}

void multiply_swiglu(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  switch (kind_of(format, path)) {
    case Kind::bf16: throw std::invalid_argument("bf16 multiply_swiglu is not supported: use multiply then quantize(swiglu)");
    case Kind::int8: return int8::multiply_swiglu(x, w, y, stream);
    case Kind::int4: return int4::multiply_swiglu(x, w, y, stream);
    case Kind::w4a8: return w4a8::multiply_swiglu(x, w, y, stream);
    case Kind::nvfp4: return nvfp4::multiply_swiglu(x, w, y, stream, path);
  }
}

bool swiglu_quant_supported(Format format, Path path, int group_size) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  static std::atomic<int> cc_cache[64]{};
  static std::atomic<int> smem_cache[64]{};
  int cc = (dev >= 0 && dev < 64) ? cc_cache[dev].load(std::memory_order_relaxed) : 0;
  int smem = (dev >= 0 && dev < 64) ? smem_cache[dev].load(std::memory_order_relaxed) : 0;
  if (cc == 0 || smem == 0) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return true;
    }
    cc = major * 10 + minor;
    if (dev >= 0 && dev < 64) {
      cc_cache[dev].store(cc, std::memory_order_relaxed);
      smem_cache[dev].store(smem, std::memory_order_relaxed);
    }
  }
  switch (kind_of(format, path)) {
    case Kind::int8: return cc >= 80;
    case Kind::int4:
      return smem >= int(group_size == 128 ? int4::k_swiglu_quant128_smem_bytes : int4::k_swiglu_quant256_smem_bytes);
    case Kind::w4a8: return smem >= int(w4a8::k_swiglu_quant_smem_bytes);
    case Kind::bf16:
    case Kind::nvfp4: return false;
  }
  unreachable();
}

void quantize_weight(Format format, const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  switch (format) {
    case Format::int8: return int8::quantize_weight(w, seed, out, stream);
    case Format::bf16: return bf16::quantize_weight(w, out, stream);
    case Format::int4:
      throw std::invalid_argument("int4 weights require SVDQuant calibration (calibrate_int4) or pre-calibrated checkpoint");
    case Format::nvfp4:
      throw std::invalid_argument(
          "nvfp4 weights require SmoothQuant+AWQ calibration (nvfp4::calibrate_weight) or pre-calibrated checkpoint");
  }
}

void dequantize_weight(Format format, const Weight& w, float* out, cudaStream_t stream) {
  switch (format) {
    case Format::int8: return int8::dequantize_weight(w, out, stream);
    case Format::bf16: return bf16::dequantize_weight(w, out, stream);
    case Format::int4: throw std::invalid_argument("int4 dequantize_weight is not supported");
    case Format::nvfp4: return nvfp4::dequantize_weight(w, out, stream);
  }
}

}
