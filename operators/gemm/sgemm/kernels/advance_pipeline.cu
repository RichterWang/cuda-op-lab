#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "../sgemm.h"

namespace cuda_op_lab::sgemm {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
// Two 64x64x16 stages use 21 KiB together, versus 38 KiB for K=32.
// Each stage feeds exactly one WMMA K step in the original reduction order.
constexpr int kBlockK = 16;
constexpr int lda = kBlockK + 8;
constexpr int kThreads = 256;
constexpr int ldb = kBlockN + 8;
constexpr int ldc = kBlockN + 8;
using namespace nvcuda;
using BF = __nv_bfloat16;
using AFrag = wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major>;
using BFrag = wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::row_major>;
using CFrag = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

struct __align__(32) Stage {
    BF ah[kBlockM][lda], al[kBlockM][lda];
    BF bh[kBlockK][ldb], bl[kBlockK][ldb];
};

static_assert(sizeof(Stage) == 10752);

struct Prefetch {
    static constexpr int count = kBlockM * kBlockK / (2 * kThreads);
    float2 a[count], b[count];
};

__device__ __forceinline__ int aRow(int index) {
    const int row = index / kBlockK;
    // Each warp stages four rows of eight BF16 pairs. At a 12-bank
    // stride, spacing rows by two maps them to disjoint groups of 8.
    return (row & ~7) | ((row & 3) << 1) | ((row & 4) >> 2);
}

// Decide whether each operand can use aligned pairs once per launch.
// Even strides and even column indices guarantee that a valid pair is complete.
template<bool Full, bool Vector>
__device__ __forceinline__ float2 loadPair(const float* p, int row, int col, int rows, int stride) {
    const size_t offset = static_cast<size_t>(row) * stride + col;
    if constexpr (Full)
        return *reinterpret_cast<const float2*>(p + offset);
    if constexpr (Vector)
        return row < rows && col < stride ? *reinterpret_cast<const float2*>(p + offset)
                                         : make_float2(0.0f, 0.0f);
    return make_float2(row < rows && col < stride ? p[offset] : 0.0f,
                       row < rows && col + 1 < stride ? p[offset + 1] : 0.0f);
}

template<bool Full, bool VecA, bool VecB>
__device__ __forceinline__ void prefetch(Prefetch& next, const float* A, const float* B,
                                         int M, int N, int K, int k) {
    #pragma unroll
    for (int i = 0; i < Prefetch::count; ++i) {
        const int index = 2 * (threadIdx.x + i * kThreads);
        next.a[i] = loadPair<Full, VecA>(A, blockIdx.y * kBlockM + aRow(index),
                                   k + index % kBlockK, M, K);
        next.b[i] = loadPair<Full, VecB>(B, k + index / kBlockN,
                                   blockIdx.x * kBlockN + index % kBlockN, K, N);
    }
}

__device__ __forceinline__ void splitPair(float2 v, BF* hi, BF* lo) {
    const __nv_bfloat162 h = __float22bfloat162_rn(v);
    const float2 f = __bfloat1622float2(h);
    *reinterpret_cast<__nv_bfloat162*>(hi) = h;
    *reinterpret_cast<__nv_bfloat162*>(lo) =
        __float22bfloat162_rn(make_float2(v.x - f.x, v.y - f.y));
}

__device__ __forceinline__ void publish(const Prefetch& next, Stage& tile) {
    #pragma unroll
    for (int i = 0; i < Prefetch::count; ++i) {
        const int index = 2 * (threadIdx.x + i * kThreads);
        const int ar = aRow(index), ac = index % kBlockK;
        const int br = index / kBlockN, bc = index % kBlockN;
        splitPair(next.a[i], &tile.ah[ar][ac], &tile.al[ar][ac]);
        splitPair(next.b[i], &tile.bh[br][bc], &tile.bl[br][bc]);
    }
}

__device__ __forceinline__ void consume(const Stage& tile, CFrag& main0, CFrag& main1,
                                        CFrag& correction0, CFrag& correction1) {
    const int row = (threadIdx.x / 64) * 16;
    const int col = (threadIdx.x / 32 % 2) * 32;
    AFrag ah, al;
    BFrag bh0, bl0, bh1, bl1;
    wmma::load_matrix_sync(ah, &tile.ah[row][0], lda);
    wmma::load_matrix_sync(al, &tile.al[row][0], lda);
    wmma::load_matrix_sync(bh0, &tile.bh[0][col], ldb);
    wmma::load_matrix_sync(bl0, &tile.bl[0][col], ldb);
    wmma::load_matrix_sync(bh1, &tile.bh[0][col + 16], ldb);
    wmma::load_matrix_sync(bl1, &tile.bl[0][col + 16], ldb);
    wmma::mma_sync(main0, ah, bh0, main0);
    wmma::mma_sync(main1, ah, bh1, main1);
    wmma::mma_sync(correction0, al, bh0, correction0);
    wmma::mma_sync(correction0, ah, bl0, correction0);
    wmma::mma_sync(correction1, al, bh1, correction1);
    wmma::mma_sync(correction1, ah, bl1, correction1);
}

// Keep room for three blocks per SM on sm_86, including the guarded path.
template<bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(kThreads, 3)
advance_bf16x3_pipeline_kernel(const float* __restrict__ A,
                                             const float* __restrict__ B,
                                             float* __restrict__ C,
                                             int M, int N, int K) {
    __shared__ union Storage {
        Stage tiles[2];
        float output[kBlockM * ldc];
    } smem;
    const int tid = threadIdx.x;
    const int warp_m = tid / 64;
    const int warp_n = (tid / 32 % 2) * 2;
    const int base_m = blockIdx.y * kBlockM;
    const int base_n = blockIdx.x * kBlockN;
    // The FP32 inputs need arithmetic before they can be stored as BF16.
    // Issue ordinary vector loads early and keep them in registers.
    Prefetch pending;
    if (K > 0) {
        prefetch<Full, VecA, VecB>(pending, A, B, M, N, K, 0);
        publish(pending, smem.tiles[0]);
    }
    CFrag main0, main1, correction0, correction1;
    wmma::fill_fragment(main0, 0.0f);
    wmma::fill_fragment(main1, 0.0f);
    wmma::fill_fragment(correction0, 0.0f);
    wmma::fill_fragment(correction1, 0.0f);

    __syncthreads();
    int current = 0;
    // Full tiles can issue the next loads without any per-lane guards.
    // On the guarded path, look ahead one more tile to hide the address
    // checks and scalar tail loads behind the current WMMA work.
    if constexpr (!Full) {
        if (kBlockK < K) prefetch<false, VecA, VecB>(pending, A, B, M, N, K, kBlockK);
    }
    #pragma unroll 1
    for (int k = kBlockK; k < K; k += kBlockK) {
        if constexpr (Full) {
            prefetch<true, VecA, VecB>(pending, A, B, M, N, K, k);
        } else {
            publish(pending, smem.tiles[current ^ 1]);
            if (k + kBlockK < K) prefetch<false, VecA, VecB>(pending, A, B, M, N, K, k + kBlockK);
        }
        consume(smem.tiles[current], main0, main1, correction0, correction1);
        if constexpr (Full) publish(pending, smem.tiles[current ^ 1]);
        // The next stage is ready and all warps have released the old one.
        __syncthreads();
        current ^= 1;
    }
    // Drain the final stage. K=0 skips both loads and MMA, producing zero.
    if (K > 0) consume(smem.tiles[current], main0, main1, correction0, correction1);
    // No warp reads the input tiles after this barrier. Reuse their storage
    // for a coalesced FP32 epilogue.
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < main0.num_elements; ++i) {
        main0.x[i] += correction0.x[i];
        main1.x[i] += correction1.x[i];
    }
    float* output = smem.output;
    const int output_row = warp_m * 16;
    const int output_col = warp_n * 16;
    wmma::store_matrix_sync(output + output_row * ldc + output_col,
                            main0, ldc, wmma::mem_row_major);
    wmma::store_matrix_sync(output + output_row * ldc + output_col + 16,
                            main1, ldc, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (int index = tid; index < kBlockM * kBlockN; index += kThreads) {
        const int row = index / kBlockN;
        const int col = index % kBlockN;
        if (base_m + row < M && base_n + col < N)
            C[static_cast<size_t>(base_m + row) * N + base_n + col] = output[row * ldc + col];
    }
}

}  // namespace

void launch_sgemm_advance_pipeline(const float* A, const float* B, float* C,
                                   int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    const bool vecA = K % 2 == 0 && reinterpret_cast<uintptr_t>(A) % alignof(float2) == 0;
    const bool vecB = N % 2 == 0 && reinterpret_cast<uintptr_t>(B) % alignof(float2) == 0;
    if (vecA && vecB && M % kBlockM == 0 && N % kBlockN == 0 && K % kBlockK == 0)
        advance_bf16x3_pipeline_kernel<true, true, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecA && vecB)
        advance_bf16x3_pipeline_kernel<false, true, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecA)
        advance_bf16x3_pipeline_kernel<false, true, false><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecB)
        advance_bf16x3_pipeline_kernel<false, false, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else
        advance_bf16x3_pipeline_kernel<false, false, false><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace cuda_op_lab::sgemm
