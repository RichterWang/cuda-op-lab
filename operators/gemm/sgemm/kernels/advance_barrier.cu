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
// Four warps cover the same CTA tile as Pipeline's eight warps.
constexpr int kRows = 2;  // 16x16 output fragments per warp along M
constexpr int kCols = 2;  // 16x16 output fragments per warp along N
constexpr int kWarpsN = kBlockN / (16 * kCols);
constexpr int kThreads = 32 * kWarpsN * (kBlockM / (16 * kRows));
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

struct Accum {
    CFrag main[kRows][kCols], correction[kRows][kCols];
};

struct Operands {
    AFrag ah[kRows], al[kRows];
    BFrag bh[kCols], bl[kCols];

    __device__ __forceinline__ void read(const Stage& tile, int row, int col) {
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            wmma::load_matrix_sync(ah[i], &tile.ah[row + i * 16][0], lda);
            wmma::load_matrix_sync(al[i], &tile.al[row + i * 16][0], lda);
        }
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            wmma::load_matrix_sync(bh[j], &tile.bh[0][col + j * 16], ldb);
            wmma::load_matrix_sync(bl[j], &tile.bl[0][col + j * 16], ldb);
        }
    }

    __device__ __forceinline__ void accumulate(Accum& acc) const {
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            #pragma unroll
            for (int j = 0; j < kCols; ++j) {
                auto& main = acc.main[i][j];
                auto& correction = acc.correction[i][j];
                wmma::mma_sync(main, ah[i], bh[j], main);
                wmma::mma_sync(correction, al[i], bh[j], correction);
                wmma::mma_sync(correction, ah[i], bl[j], correction);
            }
        }
    }
};

// Keep room for three blocks per SM on sm_86, including the guarded path.
template<bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(kThreads, 3)
advance_bf16x3_barrier_kernel(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__ C,
                              int M, int N, int K) {
    __shared__ union Storage {
        Stage tiles[2];
        float output[kBlockM * ldc];
    } smem;
    const int tid = threadIdx.x;
    const int warp_m = (tid / 32 / kWarpsN) * (16 * kRows);
    const int warp_n = (tid / 32 % kWarpsN) * (16 * kCols);
    const int base_m = blockIdx.y * kBlockM;
    const int base_n = blockIdx.x * kBlockN;
    // The FP32 inputs need arithmetic before they can be stored as BF16.
    // Issue ordinary vector loads early and keep them in registers.
    Prefetch pending;
    if (K > 0) {
        prefetch<Full, VecA, VecB>(pending, A, B, M, N, K, 0);
        publish(pending, smem.tiles[0]);
    }
    Accum acc;
    #pragma unroll
    for (int i = 0; i < kRows; ++i) {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            wmma::fill_fragment(acc.main[i][j], 0.0f);
            wmma::fill_fragment(acc.correction[i][j], 0.0f);
        }
    }

    int current = 0;
    __syncthreads();
    if (kBlockK < K) prefetch<Full, VecA, VecB>(pending, A, B, M, N, K, kBlockK);
    #pragma unroll 1
    for (int k = kBlockK; k < K; k += kBlockK) {
        Operands frag;
        frag.read(smem.tiles[current], warp_m, warp_n);
        publish(pending, smem.tiles[current ^ 1]);
        // All warps must release the current slot and finish publishing the
        // other slot. The current operands now live entirely in registers.
        __syncthreads();
        // Issue the next global loads before doing the current tile's MMA.
        if (k + kBlockK < K)
            prefetch<Full, VecA, VecB>(pending, A, B, M, N, K, k + kBlockK);
        frag.accumulate(acc);
        current ^= 1;
    }
    // Drain the last tile. With K=0 the accumulators stay zero.
    if (K > 0) {
        Operands frag;
        frag.read(smem.tiles[current], warp_m, warp_n);
        frag.accumulate(acc);
    }
    // No warp reads the input tiles after this barrier. Reuse their storage
    // for a coalesced FP32 epilogue.
    __syncthreads();
    float* output = smem.output;
    #pragma unroll
    for (int i = 0; i < kRows; ++i) {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            auto& main = acc.main[i][j];
            #pragma unroll
            for (int x = 0; x < main.num_elements; ++x)
                main.x[x] += acc.correction[i][j].x[x];
            wmma::store_matrix_sync(output + (warp_m + i * 16) * ldc + warp_n + j * 16,
                                    main, ldc, wmma::mem_row_major);
        }
    }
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

void launch_sgemm_advance_barrier(const float* A, const float* B, float* C,
                                  int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    const bool vecA = K % 2 == 0 && reinterpret_cast<uintptr_t>(A) % alignof(float2) == 0;
    const bool vecB = N % 2 == 0 && reinterpret_cast<uintptr_t>(B) % alignof(float2) == 0;
    if (vecA && vecB && M % kBlockM == 0 && N % kBlockN == 0 && K % kBlockK == 0)
        advance_bf16x3_barrier_kernel<true, true, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecA && vecB)
        advance_bf16x3_barrier_kernel<false, true, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecA)
        advance_bf16x3_barrier_kernel<false, true, false><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecB)
        advance_bf16x3_barrier_kernel<false, false, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else
        advance_bf16x3_barrier_kernel<false, false, false><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace cuda_op_lab::sgemm
