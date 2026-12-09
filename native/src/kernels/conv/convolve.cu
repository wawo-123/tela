#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/conv/conv.h"

#include <cutlass/conv/conv3d_problem_size.h>
#include <cutlass/conv/kernel/default_conv3d_fprop.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3::conv {

namespace {

template <Format format, bool Fp16Acc = false, bool LegacySm75 = false>
struct Operands;

template <bool LegacySm75>
struct Operands<Format::fp16, false, LegacySm75> {
  using Element = cutlass::half_t;
  using Accumulator = float;
  using Instruction = std::conditional_t<LegacySm75, cutlass::gemm::GemmShape<16, 8, 8>, cutlass::gemm::GemmShape<16, 8, 16>>;
  using Math = cutlass::arch::OpMultiplyAdd;
};

template <bool LegacySm75>
struct Operands<Format::fp16, true, LegacySm75> {
  using Element = cutlass::half_t;
  using Accumulator = cutlass::half_t;
  using Instruction = std::conditional_t<LegacySm75, cutlass::gemm::GemmShape<16, 8, 8>, cutlass::gemm::GemmShape<16, 8, 16>>;
  using Math = cutlass::arch::OpMultiplyAdd;
};

template <bool LegacySm75>
struct Operands<Format::int8, false, LegacySm75> {
  using Element = std::int8_t;
  using Accumulator = std::int32_t;
  using Instruction = std::conditional_t<LegacySm75, cutlass::gemm::GemmShape<8, 8, 16>, cutlass::gemm::GemmShape<16, 8, 32>>;
  using Math = cutlass::arch::OpMultiplyAddSaturate;
};

struct Epilogue {
  const float* x_scale;
  const float* w_scale;
  const float* bias;
  const __half* residual;
  __half* y;
  float* out_moments;
  int rows_per_item, rows_per_frame, rows, k, out_groups;
};

template <Format format, bool Fp16Acc, int block_m, int block_n, int block_k, int warp_m, int warp_n, int stages,
          bool LegacySm75 = false>
struct Tile {
  using Ops = Operands<format, Fp16Acc, LegacySm75>;
  using Element = typename Ops::Element;
  using Accumulator = typename Ops::Accumulator;
  using Layout = cutlass::layout::TensorNDHWC;
  using Arch = std::conditional_t<LegacySm75, cutlass::arch::Sm75, cutlass::arch::Sm80>;

  using Output = cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, Accumulator, float>;
  using Kernel = typename cutlass::conv::kernel::DefaultConv3dFprop<
      Element, Layout, Element, Layout, cutlass::half_t, Layout, Accumulator, cutlass::arch::OpClassTensorOp,
      Arch, cutlass::gemm::GemmShape<block_m, block_n, block_k>,
      cutlass::gemm::GemmShape<warp_m, warp_n, block_k>, typename Ops::Instruction, Output,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, stages, typename Ops::Math,
      cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;

  static constexpr int threads = Kernel::kThreadCount;
  static constexpr int alignment = 128 / cutlass::sizeof_bits<Element>::value;
  static_assert(Kernel::WarpCount::kK == 1, "the epilogue reads one K partition per accumulator");
};

// Epilogue reuses freed mainloop smem as 16 x (warp_n + 4) FP32 slices (+4 float pad avoids bank conflicts) for coalesced uint4 FP16 stores.
template <Format format, class Tile, bool EmitMoments>
__global__ void __launch_bounds__(Tile::threads) convolve_kernel(typename Tile::Kernel::Params params, Epilogue epilogue) {
  using Kernel = typename Tile::Kernel;
  using Mma = typename Kernel::Mma;
  constexpr int warp_n = Kernel::WarpShape::kN;
  constexpr int tiles_m = Kernel::WarpShape::kM / 16, tiles_n = warp_n / 8;
  constexpr int smem_stride = warp_n + 4;
  static_assert(warp_n == 32 || warp_n == 64);

  extern __shared__ __align__(128) char shared_memory[];
  auto& shared = *reinterpret_cast<typename Kernel::SharedStorage*>(shared_memory);

  typename Kernel::ThreadblockSwizzle swizzle;
  const cutlass::gemm::GemmCoord block = swizzle.get_tile_offset(params.swizzle_log_tile);
  if (params.grid_tiled_shape.m() <= block.m() || params.grid_tiled_shape.n() <= block.n()) return;

  const int thread = threadIdx.x;
  typename Mma::IteratorA iterator_a(params.iterator_A, params.problem_size, params.ptr_A, thread,
                                     cutlass::MatrixCoord(block.m() * Mma::Shape::kM, 0));
  typename Mma::IteratorB iterator_b(params.iterator_B, params.problem_size, params.ptr_B, thread,
                                     cutlass::MatrixCoord(0, block.n() * Mma::Shape::kN));
  const int warp = cutlass::canonical_warp_idx_sync(), lane = thread % 32;

  Mma mma(shared.main_loop, thread, warp, lane);
  typename Mma::FragmentC accumulators;
  accumulators.clear();
  mma(params.gemm_k_iterations, accumulators, iterator_a, iterator_b, accumulators, params.gemm_k_iterations_per_channel);
  __syncthreads();

  const int warp_row = warp % Mma::WarpCount::kM, warp_column = warp / Mma::WarpCount::kM;
  const int warp_row0 = block.m() * Mma::Shape::kM + warp_row * Kernel::WarpShape::kM;
  const int warp_col0 = block.n() * Mma::Shape::kN + warp_column * warp_n;
  float* warp_smem = reinterpret_cast<float*>(shared_memory) + warp * (16 * smem_stride);

  float w_scale[tiles_n][2];
  float bias[tiles_n][2];
#pragma unroll
  for (int n = 0; n < tiles_n; ++n) {
    const int column = warp_col0 + (lane % 4) * 2 + n * 8;
    if (column < epilogue.k) {
      bias[n][0] = epilogue.bias ? epilogue.bias[column] : 0.f;
      bias[n][1] = epilogue.bias ? epilogue.bias[column + 1] : 0.f;
      if constexpr (format == Format::int8) {
        w_scale[n][0] = epilogue.w_scale[column];
        w_scale[n][1] = epilogue.w_scale[column + 1];
      } else {
        w_scale[n][0] = 1.f;
        w_scale[n][1] = 1.f;
      }
    }
  }

  constexpr int vecs_per_row = warp_n / 8;
  constexpr int rows_per_step = 32 / vecs_per_row;
  const int local_c = (lane % vecs_per_row) * 8;
  const int global_col = warp_col0 + local_c;
  const bool col_valid = global_col < epilogue.k;

  int cur_frame = -1;
  float sum0 = 0.f, sq0 = 0.f, sum1 = 0.f, sq1 = 0.f;
  const int per_group = EmitMoments ? (epilogue.k / epilogue.out_groups) : 8;
  const int g0 = EmitMoments ? (global_col / per_group) : 0;
  const bool split_group = EmitMoments && (per_group == 4);
  auto flush_moments = [&]() {
    if constexpr (EmitMoments) {
      if (cur_frame >= 0) {

        const unsigned active = __activemask();
        if (active == 0xffffffffu) {
          if constexpr (vecs_per_row <= 16) {
#pragma unroll
            for (int off = 16; off >= vecs_per_row; off >>= 1) {
              const int peer_f = __shfl_xor_sync(0xffffffffu, cur_frame, off);
              const float ps0 = __shfl_xor_sync(0xffffffffu, sum0, off);
              const float pq0 = __shfl_xor_sync(0xffffffffu, sq0, off);
              const float ps1 = split_group ? __shfl_xor_sync(0xffffffffu, sum1, off) : 0.f;
              const float pq1 = split_group ? __shfl_xor_sync(0xffffffffu, sq1, off) : 0.f;
              if (peer_f == cur_frame) {
                if ((lane & off) == 0) {
                  sum0 += ps0; sq0 += pq0;
                  if (split_group) { sum1 += ps1; sq1 += pq1; }
                } else {
                  sum0 = sq0 = sum1 = sq1 = 0.f;
                }
              }
            }
          }
        }
        const std::size_t base = std::size_t(cur_frame) * epilogue.out_groups;
        if (sum0 != 0.f || sq0 != 0.f) {
          atomicAdd(&epilogue.out_moments[(base + g0) * 2], sum0);
          atomicAdd(&epilogue.out_moments[(base + g0) * 2 + 1], sq0);
        }
        if (split_group && (sum1 != 0.f || sq1 != 0.f)) {
          atomicAdd(&epilogue.out_moments[(base + g0 + 1) * 2], sum1);
          atomicAdd(&epilogue.out_moments[(base + g0 + 1) * 2 + 1], sq1);
        }
        sum0 = sq0 = sum1 = sq1 = 0.f;
      }
    }
  };

#pragma unroll
  for (int m = 0; m < tiles_m; ++m) {
    const int m_row0 = warp_row0 + m * 16;
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      const int local_r = lane / 4 + half_row * 8;
      const int row = m_row0 + local_r;
      float item_scale = 1.f;
      if constexpr (format == Format::int8) {
        if (row < epilogue.rows) item_scale = epilogue.x_scale[row / epilogue.rows_per_item];
      }
#pragma unroll
      for (int n = 0; n < tiles_n; ++n) {
        const auto* acc =
            reinterpret_cast<const typename Tile::Accumulator*>(&accumulators) + (m + n * tiles_m) * 4 + half_row * 2;
        float2 out;
        out.x = fmaf(float(acc[0]), item_scale * w_scale[n][0], bias[n][0]);
        out.y = fmaf(float(acc[1]), item_scale * w_scale[n][1], bias[n][1]);
        *reinterpret_cast<float2*>(&warp_smem[local_r * smem_stride + (lane % 4) * 2 + n * 8]) = out;
      }
    }
    __syncwarp();
    if (col_valid) {
#pragma unroll
      for (int r0 = 0; r0 < 16; r0 += rows_per_step) {
        const int local_r = r0 + lane / vecs_per_row;
        const int row = m_row0 + local_r;
        if (row < epilogue.rows) {
          const float* src = &warp_smem[local_r * smem_stride + local_c];
          float vals[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) vals[i] = src[i];
          const std::size_t at = std::size_t(row) * epilogue.k + global_col;
          if (epilogue.residual) {
            const uint4 rraw = *reinterpret_cast<const uint4*>(epilogue.residual + at);
            const __half2* rh2 = reinterpret_cast<const __half2*>(&rraw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 rf = __half22float2(rh2[i]);
              vals[2 * i] += rf.x;
              vals[2 * i + 1] += rf.y;
            }
          }
          uint4 out_vec;
          __half2* oh2 = reinterpret_cast<__half2*>(&out_vec);
#pragma unroll
          for (int i = 0; i < 4; ++i) oh2[i] = __float22half2_rn({vals[2 * i], vals[2 * i + 1]});
          *reinterpret_cast<uint4*>(epilogue.y + at) = out_vec;
          if constexpr (EmitMoments) {
            const int frame = row / epilogue.rows_per_frame;
            if (frame != cur_frame) {
              flush_moments();
              cur_frame = frame;
            }
            if (split_group) {
              const float2 f0 = __half22float2(oh2[0]), f1 = __half22float2(oh2[1]);
              const float2 f2 = __half22float2(oh2[2]), f3 = __half22float2(oh2[3]);
              sum0 += (f0.x + f0.y) + (f1.x + f1.y);
              sq0 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq0))));
              sum1 += (f2.x + f2.y) + (f3.x + f3.y);
              sq1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq1))));
            } else {
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const float2 fi = __half22float2(oh2[i]);
                sum0 += fi.x + fi.y;
                sq0 = fmaf(fi.x, fi.x, fmaf(fi.y, fi.y, sq0));
              }
            }
          }
        }
      }
    }
    __syncwarp();
  }
  if constexpr (EmitMoments) {
    if (col_valid) flush_moments();
  }
}

template <Format format, class Tile>
void launch(const Input& x, const Weight& w, int stride_t, int stride_hw, const __half* residual, __half* y,
            float* out_moments, int out_groups, cudaStream_t stream) {
  using Kernel = typename Tile::Kernel;
  using Element = typename Tile::Element;
  const Shape in = x.shape;
  H3_CHECK(in.c == w.c && in.c % Tile::alignment == 0 && w.k % 8 == 0,
           "convolve: channels must match, input c a multiple of " + std::to_string(Tile::alignment) +
               ", and k a multiple of 8");
  H3_CHECK(stride_t > 0 && stride_hw > 0 && in.d >= w.t && in.h >= w.r && in.w >= w.s,
           "convolve: invalid stride or spatial extent smaller than filter");
  H3_CHECK(reinterpret_cast<std::uintptr_t>(y) % 16 == 0 &&
               (!residual || reinterpret_cast<std::uintptr_t>(residual) % 16 == 0),
           "convolve: y and residual must be 16-byte aligned");
  if constexpr (format == Format::int8) {
    H3_CHECK(x.scale && w.scale, "convolve: int8 requires x.scale and w.scale");
  }
  const int z = (in.d - w.t) / stride_t + 1, p = (in.h - w.r) / stride_hw + 1, q = (in.w - w.s) / stride_hw + 1;
  if (in.n <= 0 || z <= 0 || p <= 0 || q <= 0 || w.k <= 0) return;

  const cutlass::conv::Conv3dProblemSize problem(
      cutlass::Tensor5DCoord(in.n, in.d, in.h, in.w, in.c), cutlass::Tensor5DCoord(w.k, w.t, w.r, w.s, in.c),
      cutlass::make_Coord(0, 0, 0), cutlass::make_Coord(stride_t, stride_hw, stride_hw), cutlass::make_Coord(1, 1, 1));
  const typename Tile::Layout layout_x = Tile::Layout::packed(cutlass::Tensor5DCoord(in.n, in.d, in.h, in.w, in.c));
  const typename Tile::Layout layout_w = Tile::Layout::packed(cutlass::Tensor5DCoord(w.k, w.t, w.r, w.s, in.c));
  const typename Tile::Layout layout_y = Tile::Layout::packed(cutlass::Tensor5DCoord(in.n, z, p, q, w.k));
  typename Kernel::Arguments arguments(
      problem, {const_cast<Element*>(static_cast<const Element*>(x.codes)), layout_x},
      {const_cast<Element*>(static_cast<const Element*>(w.codes)), layout_w},
      {reinterpret_cast<cutlass::half_t*>(y), layout_y}, {reinterpret_cast<cutlass::half_t*>(y), layout_y},
      typename Kernel::EpilogueOutputOp::Params(1.f, 0.f));
  const typename Kernel::Params params(arguments);

  const bool emit = out_moments != nullptr && out_groups > 0;
  if (emit) {
    H3_CHECK(w.k % out_groups == 0 && (w.k / out_groups == 4 || (w.k / out_groups) % 8 == 0),
             "convolve: out_moments requires k/out_groups == 4 or a multiple of 8");
    CUDA_CHECK(cudaMemsetAsync(out_moments, 0, moments_bytes(in.n * z, out_groups), stream));
  }
  const Epilogue epilogue{x.scale, w.scale, w.bias, residual, y, out_moments, z * p * q, p * q, in.n * z * p * q, w.k, out_groups};
  constexpr int main_smem = int(sizeof(typename Kernel::SharedStorage));
  constexpr int epi_smem = int(Kernel::Mma::WarpCount::kCount) * 16 * (Kernel::WarpShape::kN + 4) * int(sizeof(float));
  constexpr int smem = main_smem > epi_smem ? main_smem : epi_smem;
  typename Kernel::ThreadblockSwizzle swizzle;
  if (emit) {
    if constexpr (smem > 49152) kernels::configure_smem<convolve_kernel<format, Tile, true>>(smem);
    convolve_kernel<format, Tile, true><<<swizzle.get_grid_shape(params.grid_tiled_shape), Tile::threads, smem, stream>>>(params, epilogue);
  } else {
    if constexpr (smem > 49152) kernels::configure_smem<convolve_kernel<format, Tile, false>>(smem);
    convolve_kernel<format, Tile, false><<<swizzle.get_grid_shape(params.grid_tiled_shape), Tile::threads, smem, stream>>>(params, epilogue);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <Format format, bool Fp16Acc = false>
void dispatch(const Input& x, const Weight& w, int stride_t, int stride_hw, const __half* residual, __half* y,
              float* out_moments, int out_groups, cudaStream_t stream) {
  constexpr int bk = format == Format::int8 ? 64 : 32;
  const Shape in = x.shape;
  const int z = (in.d - w.t) / stride_t + 1, p = (in.h - w.r) / stride_hw + 1, q = (in.w - w.s) / stride_hw + 1;
  const std::size_t m = std::size_t(in.n) * z * p * q;
  const int k = w.k, c = in.c;
  const bool wide = kernels::device_sm_count() >= 100;
  const bool legacy_sm75 = kernels::device_cc() < 80;
  auto run = [&]<int bm, int bn, int wm, int wn, int stages>() {
    if (legacy_sm75) {
      launch<format, Tile<format, Fp16Acc, bm, bn, bk, wm, wn, 2, true>>(
          x, w, stride_t, stride_hw, residual, y, out_moments, out_groups, stream);
      return;
    }
    launch<format, Tile<format, Fp16Acc, bm, bn, bk, wm, wn, stages, false>>(x, w, stride_t, stride_hw, residual, y, out_moments, out_groups, stream);
  };

  if (k < 64 || (m <= 256 && k >= 1024 && wide)) return run.template operator()<32, 64, 32, 32, 3>();
  if (m <= 1024) return run.template operator()<64, 64, 32, 32, 4>();
  if (m <= 1280) {
    if (stride_hw == 1 && ((k <= 512 && (format == Format::int8 || !wide)) || (wide && format == Format::int8)))
      return run.template operator()<64, 64, 32, 32, 4>();
    if (!wide && k >= 1024) return run.template operator()<128, 128, 32, 64, 3>();
    if (wide && k >= 1024 && format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
    return run.template operator()<64, 128, 32, 64, 3>();
  }
  if (m <= 2560) {
    if (wide && format == Format::int8 && k >= 1024) return run.template operator()<64, 64, 32, 32, 4>();
    if (k >= 1024) return run.template operator()<128, 256, 64, 64, 3>();
    if (wide && format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
    if (!wide && format == Format::int8) return run.template operator()<128, 128, 32, 64, 3>();
    return run.template operator()<64, 128, 32, 64, 3>();
  }
  if (m <= 10240) {
    if (k <= 256 || (wide && m >= 10240)) {
      if (wide && format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
      return run.template operator()<128, 128, 32, 64, 3>();
    }
    return run.template operator()<128, 256, 64, 64, 3>();
  }
  if (k <= 128) {
    if (c <= 16) {
      if (wide) return run.template operator()<128, 128, 64, 64, 3>();
      return run.template operator()<64, 128, 32, 64, 3>();
    }
    if (stride_hw > 1) {
      if (wide && format == Format::fp16) return run.template operator()<256, 128, 64, 64, 3>();
      if (wide) return run.template operator()<128, 128, 64, 64, 3>();
      return run.template operator()<64, 128, 32, 64, 3>();
    }
    if ((m >= 1000000 && (!wide || format == Format::int8)) || (wide && m <= 70000 && format == Format::fp16))
      return run.template operator()<256, 128, 64, 64, 3>();
    return run.template operator()<128, 128, 64, 64, 3>();
  }
  if (w.t == 1 && stride_hw == 1 && m > 100000 && c == 128) return run.template operator()<128, 128, 64, 64, 3>();
  if (wide && m <= 40000) {
    if (w.t == 1 && stride_hw == 1 && format == Format::fp16) return run.template operator()<256, 128, 64, 64, 3>();
    if (w.t == 1 && stride_hw == 1 && format == Format::int8) return run.template operator()<128, 256, 64, 64, 3>();
    if (stride_hw == 1) return run.template operator()<128, 128, 32, 64, 3>();
    if (format == Format::fp16) return run.template operator()<64, 256, 32, 64, 3>();
    return run.template operator()<128, 128, 32, 64, 3>();
  }
  if (wide && format == Format::fp16 && c >= 256) return run.template operator()<64, 256, 32, 64, 3>();
  run.template operator()<128, 256, 64, 64, 3>();
}

template <Format format>
__global__ void prepare_weight_kernel(const __half* w, const __half* bias, int c, int t_all, int t_begin, Weight out) {
  using Element = std::conditional_t<format == Format::int8, std::int8_t, __half>;
  const int k = blockIdx.x, r = out.r, s = out.s, c_padded = out.c;
  const std::size_t taps = std::size_t(out.t) * r * s, per_channel = taps * c_padded;
  const std::size_t source_channel = std::size_t(k) * c;
  float scale = 1.f;
  if constexpr (format == Format::int8) {
    __shared__ float peak[32];
    float largest = 0.f;
    for (std::size_t i = threadIdx.x; i < taps * c; i += blockDim.x) {
      const std::size_t tap = i / c, channel = i % c;
      largest = fmaxf(largest, fabsf(__half2float(w[((source_channel + channel) * t_all + t_begin) * r * s + tap])));
    }
    for (int offset = 16; offset > 0; offset /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    if (threadIdx.x % 32 == 0) peak[threadIdx.x / 32] = largest;
    __syncthreads();
    largest = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) largest = fmaxf(largest, peak[i]);
    scale = largest / 127.f;
    if (threadIdx.x == 0) out.scale[k] = scale;
  }
  if (threadIdx.x == 0) out.bias[k] = bias ? __half2float(bias[k]) : 0.f;
  for (std::size_t i = threadIdx.x; i < per_channel; i += blockDim.x) {
    const std::size_t tap = i / c_padded, channel = i % c_padded;
    float value = 0.f;
    if (channel < std::size_t(c)) value = __half2float(w[((source_channel + channel) * t_all + t_begin) * r * s + tap]);
    Element* code = static_cast<Element*>(out.codes) + std::size_t(k) * per_channel + i;
    if constexpr (format == Format::int8)
      *code = scale > 0.f ? std::int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale)))) : std::int8_t(0);
    else
      *code = __float2half_rn(value);
  }
}

__global__ void prepare_weight_rot_kernel(const __half* w, const __half* bias, int c, int t_all, int t_begin, Weight out) {
  __shared__ float buf[256];
  __shared__ float peak[8];
  __shared__ float s_scale;
  const int k = blockIdx.x, r = out.r, s = out.s, tid = threadIdx.x;
  const int block_c = c < 256 ? c : 256;
  const std::size_t taps = std::size_t(out.t) * r * s, per_channel = taps * c;
  const std::size_t source_channel = std::size_t(k) * c;
  const float inv_sqrt = rsqrtf(float(block_c));

  auto fwht_block = [&](std::size_t tap, int c0) {
    if (tid < block_c) buf[tid] = __half2float(w[((source_channel + c0 + tid) * t_all + t_begin) * r * s + tap]);
    __syncthreads();
    for (int stride = 1; stride < block_c; stride <<= 1) {
      if (tid < block_c / 2) {
        const int i = (tid / stride) * (2 * stride) + (tid % stride);
        const float a = buf[i], b = buf[i + stride];
        buf[i] = a + b, buf[i + stride] = a - b;
      }
      __syncthreads();
    }
  };

  float largest = 0.f;
  for (std::size_t tap = 0; tap < taps; ++tap) {
    for (int c0 = 0; c0 < c; c0 += block_c) {
      fwht_block(tap, c0);
      if (tid < block_c) largest = fmaxf(largest, fabsf(buf[tid] * inv_sqrt));
      __syncthreads();
    }
  }
  for (int offset = 16; offset > 0; offset /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
  if (tid % 32 == 0) peak[tid / 32] = largest;
  __syncthreads();
  if (tid == 0) {
    largest = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) largest = fmaxf(largest, peak[i]);
    s_scale = largest / 127.f;
    out.scale[k] = s_scale;
    out.bias[k] = bias ? __half2float(bias[k]) : 0.f;
  }
  __syncthreads();

  const float scale = s_scale;
  std::int8_t* codes = static_cast<std::int8_t*>(out.codes) + std::size_t(k) * per_channel;
  for (std::size_t tap = 0; tap < taps; ++tap) {
    for (int c0 = 0; c0 < c; c0 += block_c) {
      fwht_block(tap, c0);
      if (tid < block_c) {
        const float value = buf[tid] * inv_sqrt;
        codes[tap * c + c0 + tid] =
            scale > 0.f ? std::int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale)))) : std::int8_t(0);
      }
      __syncthreads();
    }
  }
}

__global__ void finalize_moments_kernel(const float* __restrict__ moments, int groups, double inv_n, double eps,
                                        float2* __restrict__ out) {
  const int frame = blockIdx.x, g = threadIdx.x;
  if (g >= groups) return;
  const std::size_t idx = std::size_t(frame) * groups + g;
  const double mean = double(moments[idx * 2]) * inv_n;
  const double var = fmax(0.0, double(moments[idx * 2 + 1]) * inv_n - mean * mean);
  out[idx] = make_float2(float(mean), float(1.0 / sqrt(var + eps)));
}

constexpr bool is_int8_format(Format format) { return format == Format::int8 || format == Format::int8_rot; }

}

std::size_t weight_bytes(Format format, int k, int t, int r, int s, int c) {
  const bool is_int8 = is_int8_format(format);
  const std::size_t codes = std::size_t(k) * t * r * s * c * (is_int8 ? 1 : 2);
  const std::size_t vector = round_up(std::size_t(k) * sizeof(float), 16);
  return round_up(codes, 16) + (is_int8 ? vector : 0) + vector;
}

Weight weight_at(Format format, void* memory, int k, int t, int r, int s, int c) {
  const bool is_int8 = is_int8_format(format);
  const std::size_t codes = round_up(std::size_t(k) * t * r * s * c * (is_int8 ? 1 : 2), 16);
  const std::size_t vector = round_up(std::size_t(k) * sizeof(float), 16);
  auto* base = static_cast<std::byte*>(memory);
  Weight w{.codes = base, .scale = nullptr, .bias = nullptr, .k = k, .t = t, .r = r, .s = s, .c = c};
  if (is_int8) {
    w.scale = reinterpret_cast<float*>(base + codes);
    w.bias = reinterpret_cast<float*>(base + codes + vector);
  } else {
    w.bias = reinterpret_cast<float*>(base + codes);
  }
  return w;
}

void prepare_weight(Format format, const __half* w, const __half* bias, int k, int c, int t, int r, int s, int t_begin,
                    const Weight& out, cudaStream_t stream) {
  H3_CHECK(t_begin >= 0 && t_begin < t && out.k == k && out.r == r && out.s == s && out.t == t - t_begin && out.c >= c,
           "prepare_weight: the output weight's extents do not match the stored weight");
  const bool rot_ok = (c >= 16 && c <= 256 && (c & (c - 1)) == 0) || (c > 256 && c % 256 == 0);
  H3_CHECK(format != Format::int8_rot || (out.c == c && rot_ok),
           "prepare_weight: int8_rot requires power-of-2 channels in [16, 256] or multiple of 256");
  if (k <= 0) return;
  if (format == Format::int8_rot) prepare_weight_rot_kernel<<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  else if (format == Format::int8) prepare_weight_kernel<Format::int8><<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  else prepare_weight_kernel<Format::fp16><<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t moments_bytes(int frames, int groups) {
  return round_up(std::size_t(frames) * groups * 2 * sizeof(float), std::size_t(256));
}

void finalize_moments(const float* moments, int frames, int groups, int count_per_group, float eps, float* out,
                      cudaStream_t stream) {
  if (frames <= 0 || groups <= 0) return;
  finalize_moments_kernel<<<unsigned(frames), unsigned(groups), 0, stream>>>(
      moments, groups, 1.0 / double(count_per_group), double(eps), reinterpret_cast<float2*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, cudaStream_t stream, float* out_moments, int out_groups) {
  H3_CHECK(path == Path::base || path == Path::fast, "convolve: unsupported path " + std::to_string(int(path)));
  if (is_int8_format(format))
    dispatch<Format::int8, false>(x, w, stride_t, stride_hw, residual, y, out_moments, out_groups, stream);
  else if (path == Path::fast)
    dispatch<Format::fp16, true>(x, w, stride_t, stride_hw, residual, y, out_moments, out_groups, stream);
  else
    dispatch<Format::fp16, false>(x, w, stride_t, stride_hw, residual, y, out_moments, out_groups, stream);
}

}
