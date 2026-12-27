#pragma once

#include <cuda_runtime.h>

namespace cuda_op_lab::sgemm {

void launch_sgemm_naive(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// kernel for shared memory
void launch_sgemm_shared_mem(
    const float* a,
    const float* b, 
    float* c,
    int m, 
    int n, 
    int k,
    cudaStream_t stream = nullptr);
    
// kernel for shared memory and tile register optimize
void launch_sgemm_register_tiled(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);
    
// kernel for vector access, reg read and write, more single thread workload
void launch_sgemm_vec_reg(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// kernel for double buffering, vector write back
void launch_sgemm_double_buf(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// kernel to solve bank conflict, introduce pipleine
void launch_sgemm_asynchronous(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// 64x64x32 async variant; scalar fallback for non-4-aligned row strides.
void launch_sgemm_asynchronous_tile32(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Ampere Tensor Core SGEMM using a three-product BF16 decomposition.
void launch_sgemm_advance(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Same BF16x3 math as launch_sgemm_advance, with padded shared tiles.
void launch_sgemm_advance_padded(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Padded BF16x3 with register prefetch and two shared-memory stages.
void launch_sgemm_advance_pipeline(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// BF16x3 with four warps sharing the two pipeline stages.
void launch_sgemm_advance_barrier(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Vectorized BF16x3 with explicit shared matrix loads and early prefetch.
void launch_sgemm_advance_prefetch(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Four warps alternate high-product MMA and register prefetch order.
void launch_sgemm_advance_staggered(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Reuse residual fragment slots within the 32x32 warp tile.
void launch_sgemm_advance_fragments(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Share BF16 splits of B across a 128x64 CTA.
void launch_sgemm_advance_split(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Combine register fragment reuse with shared B splits.
void launch_sgemm_advance_combined(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Prefetch with an early residual MMA row and interleaved main products.
void launch_sgemm_advance_mma(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// MMA with a specialized right edge for incomplete N tiles.
void launch_sgemm_advance_tail(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);

// Enqueue one BF16x3 kernel and return its name ("None" for empty output).
// Uses a shape/SM heuristic unless the caller explicitly tuned this shape.
const char* launch_sgemm_advance_auto(const float* a, const float* b, float* c,
                                      int m, int n, int k, cudaStream_t stream = nullptr);

// Optional synchronous calibration for repeated shapes. Writes C multiple
// times, waits on stream events, and cannot run during graph capture.
// Choices are local to this host thread, keyed by shape and pointer alignment.
// The last 64 distinct entries are retained until a device switch is observed.
cudaError_t tune_sgemm_advance_auto(const float* a, const float* b, float* c,
                                   int m, int n, int k, cudaStream_t stream = nullptr);

// BF16x3 with one producer warp and four consumer warps.
void launch_sgemm_advance_warp_specialized(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr
);
}  // namespace cuda_op_lab::sgemm
