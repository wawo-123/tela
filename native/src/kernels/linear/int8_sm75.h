#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace h3::linear::int8_sm75 {

// Turing (< sm_80) INT8 GEMM backend: fp16/int8 mma.sync emulation, 32 KiB SMEM, no cp.async.
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

}  // namespace h3::linear::int8_sm75
