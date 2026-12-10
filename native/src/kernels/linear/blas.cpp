#include "kernels/linear/blas.h"

#include "core/check.h"

#include <cuda_fp16.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace h3::linear {
namespace {

struct Descs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;

  ~Descs() {
    if (y) cublasLtMatrixLayoutDestroy(y);
    if (x) cublasLtMatrixLayoutDestroy(x);
    if (w) cublasLtMatrixLayoutDestroy(w);
    if (op) cublasLtMatmulDescDestroy(op);
  }
  Descs() = default;
  Descs(const Descs&) = delete;
  Descs& operator=(const Descs&) = delete;
};

struct PrefGuard {
  cublasLtMatmulPreference_t pref = nullptr;
  ~PrefGuard() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
  }
  PrefGuard() = default;
  PrefGuard(const PrefGuard&) = delete;
  PrefGuard& operator=(const PrefGuard&) = delete;
};

struct AlgoKey {
  int device, m, n, k, batches;
  std::int64_t ldw, ldx, ldy, stride_w, stride_x, stride_y;
  int ab_type, cd_type, compute;
  std::uint32_t min_align;
  std::size_t ws_bytes;
  bool trans_w, trans_x, has_bias, has_beta;
  bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
  std::size_t operator()(const AlgoKey& a) const noexcept {
    std::size_t h = 14695981039346656037ull;
    auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(std::uint64_t(a.device));
    mix(std::uint64_t(a.m) | (std::uint64_t(a.n) << 32));
    mix(std::uint64_t(a.k) | (std::uint64_t(a.batches) << 32));
    mix(std::uint64_t(a.ldw));
    mix(std::uint64_t(a.ldx));
    mix(std::uint64_t(a.ldy));
    mix(std::uint64_t(a.stride_w));
    mix(std::uint64_t(a.stride_x));
    mix(std::uint64_t(a.stride_y));
    mix((std::uint64_t(a.ab_type) << 16) | (std::uint64_t(a.cd_type) << 8) | std::uint64_t(a.compute));
    mix((std::uint64_t(a.min_align) << 4) | (std::uint64_t(a.trans_w) << 3) | (std::uint64_t(a.trans_x) << 2) |
        (std::uint64_t(a.has_bias) << 1) | std::uint64_t(a.has_beta));
    mix(std::uint64_t(a.ws_bytes));
    return h;
  }
};

struct CachedEntry {
  Descs d;
  bool found = false;
  cublasLtMatmulAlgo_t algo{};
};

constexpr std::size_t k_max_cached_algos = 1024;
constexpr int k_max_heuristics = 16;
constexpr int k_max_devices = 64;

bool is_fp8(cudaDataType t) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
  return t == CUDA_R_8F_E4M3 || t == CUDA_R_8F_E5M2;
#else
  (void)t;
  return false;
#endif
}

bool try_pin_config(cublasLtHandle_t lt, const Descs& d, const cublasLtMatmulHeuristicResult_t* heur, int found,
                    std::size_t ws_bytes, int tile, int stages, cublasLtMatmulAlgo_t& out) {
  for (int i = 0; i < found; ++i) {
    if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
    cublasLtMatmulAlgo_t cand = heur[i].algo;
    if (tile >= 0 &&
        cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) !=
            CUBLAS_STATUS_SUCCESS)
      continue;
    if (stages >= 0 &&
        cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)) !=
            CUBLAS_STATUS_SUCCESS)
      continue;
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(lt, d.op, d.w, d.x, d.y, d.y, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
      out = cand;
      return true;
    }
  }
  return false;
}

void check_lt(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed with status " + std::to_string(int(status)));
}

cublasLtHandle_t lt_handle(int device) {
  if (device < 0 || device >= k_max_devices)
    throw std::runtime_error("lt_handle: CUDA device out of range: " + std::to_string(device));
  static std::array<std::atomic<cublasLtHandle_t>, k_max_devices> table{};
  if (cublasLtHandle_t h = table[device].load(std::memory_order_acquire)) return h;
  static std::mutex init_mu;
  std::lock_guard<std::mutex> lock(init_mu);
  if (cublasLtHandle_t h = table[device].load(std::memory_order_relaxed)) return h;
  int prev = -1;
  const bool switched = (cudaGetDevice(&prev) == cudaSuccess && prev != device);
  if (switched) CUDA_CHECK(cudaSetDevice(device));
  cublasLtHandle_t created = nullptr;
  try {
    check_lt(cublasLtCreate(&created), "cublasLtCreate");
  } catch (...) {
    if (switched) (void)cudaSetDevice(prev);
    throw;
  }
  if (switched) {
    try {
      CUDA_CHECK(cudaSetDevice(prev));
    } catch (...) {
      if (created) cublasLtDestroy(created);
      throw;
    }
  }
  table[device].store(created, std::memory_order_release);
  return created;
}

bool select_algo(cublasLtHandle_t lt, int sm, const DenseGemm& g, const Descs& d, std::size_t ws_bytes,
                 cublasLtMatmulAlgo_t& out) {
  PrefGuard pg;
  check_lt(cublasLtMatmulPreferenceCreate(&pg.pref), "cublasLtMatmulPreferenceCreate");
  if (ws_bytes > 0) {
    check_lt(cublasLtMatmulPreferenceSetAttribute(pg.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                  sizeof(ws_bytes)),
             "PREF_WORKSPACE");
  }
  if (g.min_align > 0) {
    for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
      check_lt(cublasLtMatmulPreferenceSetAttribute(pg.pref, attr, &g.min_align, sizeof(g.min_align)),
               "PREF_ALIGNMENT");
    }
  }

  cublasLtMatmulHeuristicResult_t heur[k_max_heuristics]{};
  int found = 0;
  const cublasStatus_t st =
      cublasLtMatmulAlgoGetHeuristic(lt, d.op, d.w, d.x, d.y, d.y, pg.pref, k_max_heuristics, heur, &found);
  if (st != CUBLAS_STATUS_SUCCESS || found <= 0) return false;

  int first_ok = -1;
  for (int i = 0; i < found; ++i) {
    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ws_bytes) {
      first_ok = i;
      break;
    }
  }
  if (first_ok < 0) return false;
  out = heur[first_ok].algo;

  const bool large = (g.m >= 1024 && g.n >= 1024 && g.k >= 1024 && g.batches == 1);
  if (!large) return true;

  if (sm == 86 && g.ab_type == CUDA_R_8I) {
    if (try_pin_config(lt, d, heur, found, ws_bytes, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64x5, out))
      return true;
    if (try_pin_config(lt, d, heur, found, ws_bytes, CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_64x6, out))
      return true;
    try_pin_config(lt, d, heur, found, ws_bytes, CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_128x5, out);
  } else if (sm == 89) {
    if (g.ab_type == CUDA_R_16BF) {
      try_pin_config(lt, d, heur, found, ws_bytes, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x5, out);
    } else if (is_fp8(g.ab_type)) {
      try_pin_config(lt, d, heur, found, ws_bytes, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64x3, out);
    }
  }
  return true;
}

}

namespace {

int resolve_device(int dev) {
  if (dev >= 0) return dev;
  int cur = 0;
  CUDA_CHECK(cudaGetDevice(&cur));
  return cur;
}

}  // namespace

int device_sm(int dev) {
  constexpr int k_max = 64;
  static std::atomic<int> cache[k_max]{};
  dev = resolve_device(dev);
  if (dev >= 0 && dev < k_max) {
    const int hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  const int sm = major * 10 + minor;
  if (dev >= 0 && dev < k_max) cache[dev].store(sm, std::memory_order_relaxed);
  return sm;
}

int device_smem_optin_bytes(int dev) {
  constexpr int k_max = 64;
  static std::atomic<int> cache[k_max]{};
  dev = resolve_device(dev);
  if (dev >= 0 && dev < k_max) {
    const int hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int bytes = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (dev >= 0 && dev < k_max) cache[dev].store(bytes, std::memory_order_relaxed);
  return bytes;
}

std::size_t device_l2_bytes(int dev) {
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  static std::atomic<std::size_t> cache[k_max_devices]{};
  if (dev >= 0 && dev < k_max_devices) {
    const std::size_t hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int l2 = 0;
  if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  const std::size_t bytes = l2 > 0 ? std::size_t(l2) : 0;
  if (dev >= 0 && dev < k_max_devices) cache[dev].store(bytes, std::memory_order_relaxed);
  return bytes;
}

bool try_dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;

  const int w_rows = g.trans_w ? g.k : g.n;
  const int w_cols = g.trans_w ? g.n : g.k;
  const int x_rows = g.trans_x ? g.m : g.k;
  const int x_cols = g.trans_x ? g.k : g.m;
  const std::int64_t ldw = g.ldw > 0 ? g.ldw : w_rows;
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : x_rows;
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  if (device_sm(device) < 80 && g.ab_type == CUDA_R_16BF && g.cd_type == CUDA_R_16BF) {
    sm75_bf16_dense_gemm(g, stream);
    return true;
  }
  const cublasLtHandle_t lt = lt_handle(device);
  const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
  const AlgoKey key{device, g.m, g.n, g.k, g.batches, ldw, ldx, ldy, g.stride_w, g.stride_x, g.stride_y, int(g.ab_type),
                    int(g.cd_type), int(g.compute), g.min_align, ws_bytes, g.trans_w, g.trans_x, g.bias != nullptr,
                    g.beta != 0.f};

  thread_local std::unordered_map<AlgoKey, std::unique_ptr<CachedEntry>, AlgoKeyHash> algo_cache;
  CachedEntry* entry = nullptr;
  if (const auto it = algo_cache.find(key); it != algo_cache.end()) {
    entry = it->second.get();
  } else {
    auto created = std::make_unique<CachedEntry>();
    Descs& d = created->d;
    const int sm = device_sm(device);
    const cublasComputeType_t eff_compute =
        (sm < 80 && g.compute == CUBLAS_COMPUTE_32F_FAST_TF32) ? CUBLAS_COMPUTE_32F : g.compute;
    const cudaDataType scale_type = (eff_compute == CUBLAS_COMPUTE_16F) ? CUDA_R_16F : CUDA_R_32F;
    check_lt(cublasLtMatmulDescCreate(&d.op, eff_compute, scale_type), "cublasLtMatmulDescCreate");
    const cublasOperation_t op_w = g.trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_x = g.trans_x ? CUBLAS_OP_T : CUBLAS_OP_N;
    check_lt(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)), "TRANSA");
    check_lt(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)), "TRANSB");
    if (sm == 89 && is_fp8(g.ab_type)) {
      const std::int8_t fast_accum = 1;
      check_lt(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)),
               "FAST_ACCUM");
    }
    if (g.bias != nullptr) {
      const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
      check_lt(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)),
               "EPILOGUE");
      check_lt(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &g.cd_type, sizeof(g.cd_type)),
               "BIAS_DATA_TYPE");
      check_lt(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &g.bias, sizeof(g.bias)),
               "BIAS_POINTER");
    }

    const auto make_layout = [&](cublasLtMatrixLayout_t* out, cudaDataType dtype, int rows, int cols, std::int64_t ld,
                                 std::int64_t stride) {
      check_lt(cublasLtMatrixLayoutCreate(out, dtype, rows, cols, ld), "cublasLtMatrixLayoutCreate");
      if (g.batches > 1) {
        check_lt(
            cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &g.batches, sizeof(g.batches)),
            "BATCH_COUNT");
        check_lt(cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                                  sizeof(stride)),
                 "BATCH_OFFSET");
      }
    };
    make_layout(&d.w, g.ab_type, w_rows, w_cols, ldw, g.stride_w);
    make_layout(&d.x, g.ab_type, x_rows, x_cols, ldx, g.stride_x);
    make_layout(&d.y, g.cd_type, g.n, g.m, ldy, g.stride_y);

    created->found = select_algo(lt, sm, g, d, ws_bytes, created->algo);
    if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
    entry = created.get();
    algo_cache.emplace(key, std::move(created));
  }

  if (!entry->found) return false;
  if (g.bias != nullptr) {
    check_lt(cublasLtMatmulDescSetAttribute(entry->d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &g.bias, sizeof(g.bias)),
             "BIAS_POINTER");
  }

  const __half alpha_h = __float2half_rn(g.alpha);
  const __half beta_h = __float2half_rn(g.beta);
  const void* alpha_ptr = (g.compute == CUBLAS_COMPUTE_16F) ? static_cast<const void*>(&alpha_h)
                                                            : static_cast<const void*>(&g.alpha);
  const void* beta_ptr = (g.compute == CUBLAS_COMPUTE_16F) ? static_cast<const void*>(&beta_h)
                                                           : static_cast<const void*>(&g.beta);
  check_lt(cublasLtMatmul(lt, entry->d.op, alpha_ptr, g.w, entry->d.w, g.x, entry->d.x, beta_ptr, g.y,
                          entry->d.y, g.y, entry->d.y, &entry->algo, g.workspace, ws_bytes, stream),
           "cublasLtMatmul");
  return true;
}

void dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (!try_dense_gemm(g, stream))
    throw std::runtime_error("dense_gemm: cuBLASLt has no algorithm for " + std::to_string(g.m) + " x " +
                             std::to_string(g.n) + " x " + std::to_string(g.k) + " (ab " +
                             std::to_string(int(g.ab_type)) + ", cd " + std::to_string(int(g.cd_type)) +
                             ", compute " + std::to_string(int(g.compute)) + ", ld " + std::to_string(g.ldw) +
                             "/" + std::to_string(g.ldx) + "/" + std::to_string(g.ldy) + ", stride " +
                             std::to_string(g.stride_w) + "/" + std::to_string(g.stride_x) + "/" +
                             std::to_string(g.stride_y) + ", trans " +
                             std::to_string(int(g.trans_w)) + std::to_string(int(g.trans_x)) + ", batches " +
                             std::to_string(g.batches) + ", align " + std::to_string(g.min_align) + ", bias " +
                             std::to_string(g.bias != nullptr) + ", beta " + std::to_string(g.beta) + ")");
}

void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
              int ldb, float beta, float* c, int ldc, bool use_tf32, void* ws, std::size_t ws_bytes,
              cudaStream_t stream) {
  dense_gemm(DenseGemm{.w = b,
                       .x = a,
                       .y = c,
                       .m = m,
                       .n = n,
                       .k = k,
                       .ab_type = CUDA_R_32F,
                       .cd_type = CUDA_R_32F,
                       .compute = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                       .ldx = lda,
                       .ldy = ldc,
                       .alpha = alpha,
                       .beta = beta,
                       .workspace = ws,
                       .workspace_bytes = ws_bytes,
                       .ldw = ldb,
                       .trans_w = trans_b,
                       .trans_x = trans_a},
             stream);
}

}
