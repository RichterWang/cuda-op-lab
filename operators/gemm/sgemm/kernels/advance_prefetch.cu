#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstring>
#include <type_traits>

#include "../sgemm.h"

namespace cuda_op_lab::sgemm {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
// Two 64x64x16 stages use 21 KiB together, versus 38 KiB for K=32.
// Each stage feeds exactly one MMA K step in the original reduction order.
constexpr int kBlockK = 16;
constexpr int lda = kBlockK + 8;
// Four warps cover the same CTA tile as Pipeline's eight warps.
constexpr int kRows = 2;  // 16x16 output fragments per warp along M
constexpr int kCols = 2;  // 16x16 output fragments per warp along N
constexpr int kWarpsN = kBlockN / (16 * kCols);
constexpr int kThreads = 32 * kWarpsN * (kBlockM / (16 * kRows));
constexpr int ldb = kBlockN + 8;
using BF = __nv_bfloat16;
struct Fragment { unsigned reg[4]; };
struct CFrag { float x[8]; };

// Two m16n8k16 operations cover a 16x16 result. Keep the accumulator
// order explicit so we can store the pairs directly without WMMA scratch.
__device__ __forceinline__ void mma(CFrag& d, const Fragment& a, const Fragment& b) {
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        float* f = d.x + 4 * n;
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
            : "r"(a.reg[0]), "r"(a.reg[1]), "r"(a.reg[2]), "r"(a.reg[3]),
              "r"(b.reg[n * 2]), "r"(b.reg[n * 2 + 1]));
    }
}

template<int Rows>
struct __align__(32) Stage {
    BF ah[Rows][lda], al[Rows][lda];
    BF bh[kBlockK][ldb], bl[kBlockK][ldb];
};

static_assert(sizeof(Stage<64>) == 10752);
static_assert(sizeof(Stage<128>) == 16896);

// Doubling M shares each split B tile across four warp rows instead of
// two. Each thread still loads two A vectors, but only one B vector.
template<int Rows>
struct Prefetch {
    static constexpr int threads = kThreads * (Rows / kBlockM);
    static constexpr int countA = Rows * kBlockK / (4 * threads);
    static constexpr int countB = kBlockN * kBlockK / (4 * threads);
    static_assert(countA >= countB && kBlockN * kBlockK == 4 * threads * countB);
    float4 a[countA], b[countB];
};

__device__ __forceinline__ int aRow(int index) {
    const int row = index / kBlockK;
    // A half warp stores four rows of eight banks each. With a 12-bank
    // stride, rows spaced by two start at banks 0, 24, 16 and 8.
    return (row & ~7) | ((row & 3) << 1) | ((row & 4) >> 2);
}

template<bool Full, bool Vector>
__device__ __forceinline__ float4 loadFour(const float* p, int row, int col, int rows, int stride) {
    const size_t offset = static_cast<size_t>(row) * stride + col;
    if constexpr (!Full) {
        if (row >= rows || col >= stride) return make_float4(0, 0, 0, 0);
    }
    if constexpr (Vector) return *reinterpret_cast<const float4*>(p + offset);
    // A complete tile can still have an unaligned row stride.
    if constexpr (Full) return make_float4(p[offset], p[offset + 1], p[offset + 2], p[offset + 3]);
    return make_float4(p[offset], col + 1 < stride ? p[offset + 1] : 0.0f,
                       col + 2 < stride ? p[offset + 2] : 0.0f,
                       col + 3 < stride ? p[offset + 3] : 0.0f);
}

template<bool Full, bool VecA, bool VecB, bool FullA, int Rows>
__device__ __forceinline__ void prefetch(Prefetch<Rows>& next, const float* A, const float* B,
                                         int M, int N, int K, int k, int baseM, int baseN) {
    #pragma unroll
    for (int i = 0; i < Prefetch<Rows>::countA; ++i) {
        const int index = 4 * (threadIdx.x + i * Prefetch<Rows>::threads);
        next.a[i] = loadFour<FullA, VecA>(A, baseM + aRow(index), k + index % kBlockK, M, K);
        if (i < Prefetch<Rows>::countB)
            next.b[i] = loadFour<Full, VecB>(B, k + index / kBlockN,
                                            baseN + index % kBlockN, K, N);
    }
}

__device__ __forceinline__ unsigned bits(__nv_bfloat162 h) {
    unsigned word;
    memcpy(&word, &h, sizeof(word));
    return word;
}

// Each aligned four-float load produces two 64-bit shared stores.
__device__ __forceinline__ void splitFour(float4 v, BF* hi, BF* lo) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    const float2 x = __bfloat1622float2(a);
    const float2 y = __bfloat1622float2(b);
    const __nv_bfloat162 u = __floats2bfloat162_rn(v.x - x.x, v.y - x.y);
    const __nv_bfloat162 w = __floats2bfloat162_rn(v.z - y.x, v.w - y.y);
    *reinterpret_cast<uint2*>(hi) = make_uint2(bits(a), bits(b));
    *reinterpret_cast<uint2*>(lo) = make_uint2(bits(u), bits(w));
}

template<int Rows>
__device__ __forceinline__ void publish(const Prefetch<Rows>& next, Stage<Rows>& tile) {
    #pragma unroll
    for (int i = 0; i < Prefetch<Rows>::countA; ++i) {
        const int index = 4 * (threadIdx.x + i * Prefetch<Rows>::threads);
        const int ar = aRow(index), ac = index % kBlockK;
        const int br = index / kBlockN, bc = index % kBlockN;
        splitFour(next.a[i], &tile.ah[ar][ac], &tile.al[ar][ac]);
        if (i < Prefetch<Rows>::countB)
            splitFour(next.b[i], &tile.bh[br][bc], &tile.bl[br][bc]);
    }
}

template<int R, int C>
struct WarpAccum {
    CFrag main[R][C], correction[R][C];
};
using Accum = WarpAccum<kRows, kCols>;

// Each group of eight lanes provides the rows of one 8x8 quadrant.
// The B operand of row.col MMA needs the transposed register layout.
template<bool Transpose>
__device__ __forceinline__ void loadMatrix(Fragment& d, const BF* p, int stride) {
    const int lane = threadIdx.x % 32;
    const unsigned addr = __cvta_generic_to_shared(p + (lane % 16) * stride + (lane / 16) * 8);
    auto* r = d.reg;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
    }
}

template<int R, int C>
struct Operands {
    Fragment ah[R], al[R];
    Fragment bh[C], bl[C];

    template<int Rows>
    __device__ __forceinline__ void read(const Stage<Rows>& tile, int row, int col) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            loadMatrix<false>(ah[i], &tile.ah[row + i * 16][0], lda);
            loadMatrix<false>(al[i], &tile.al[row + i * 16][0], lda);
        }
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            loadMatrix<true>(bh[j], &tile.bh[0][col + j * 16], ldb);
            loadMatrix<true>(bl[j], &tile.bl[0][col + j * 16], ldb);
        }
    }

    // Start one row of independent m16n8 residual accumulators.
    template<int Row>
    __device__ __forceinline__ void beginCorrection(WarpAccum<R, C>& acc) const {
        #pragma unroll
        for (int j = 0; j < C; ++j)
            mma(acc.correction[Row][j], al[Row], bh[j]);
    }

    __device__ __forceinline__ void finishScheduled(WarpAccum<R, C>& acc) const {
        if constexpr (R == 2) beginCorrection<1>(acc);
        // Schedule independent main products between the two updates
        // to each residual accumulator. Keep the order within each sum.
        accumulate<true, false>(acc);
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            #pragma unroll
            for (int j = 0; j < C; ++j)
                mma(acc.correction[i][j], ah[i], bl[j]);
        }
    }

    template<bool Main = true, bool Residual = true>
    __device__ __forceinline__ void accumulate(WarpAccum<R, C>& acc) const {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                auto& main = acc.main[i][j];
                auto& correction = acc.correction[i][j];
                if constexpr (Main) mma(main, ah[i], bh[j]);
                if constexpr (Residual) {
                    mma(correction, al[i], bh[j]);
                    mma(correction, ah[i], bl[j]);
                }
            }
        }
    }
};

// Register block for a 2x2 array of 16x16 outputs. Keep Ah and Bh live
// across both phases. Consume Al*Bh before recycling the two Al slots
// for Bl. The correction accumulator still sees Al*Bh then Ah*Bl.
struct ReusedOperands {
    static_assert(kRows == kCols);
    Fragment ah[kRows], bh[kCols], low[kRows];

    template<int Rows>
    __device__ __forceinline__ void readAndCorrect(const Stage<Rows>& tile, int row,
                                                   int col, Accum& acc) {
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            loadMatrix<false>(ah[i], &tile.ah[row + i * 16][0], lda);
            loadMatrix<false>(low[i], &tile.al[row + i * 16][0], lda);
        }
        #pragma unroll
        for (int j = 0; j < kCols; ++j)
            loadMatrix<true>(bh[j], &tile.bh[0][col + j * 16], ldb);
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            #pragma unroll
            for (int j = 0; j < kCols; ++j)
                mma(acc.correction[i][j], low[i], bh[j]);
        }
        #pragma unroll
        for (int j = 0; j < kCols; ++j)
            loadMatrix<true>(low[j], &tile.bl[0][col + j * 16], ldb);
    }

    __device__ __forceinline__ void accumulate(Accum& acc) const {
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            #pragma unroll
            for (int j = 0; j < kCols; ++j) {
                mma(acc.main[i][j], ah[i], bh[j]);
                mma(acc.correction[i][j], ah[i], low[j]);
            }
        }
    }
};

enum class Schedule { Prefetch, Staggered, Fragments, Split, Combined, Mma };

template<Schedule S>
constexpr int blockRows = S == Schedule::Split || S == Schedule::Combined ? 128 : kBlockM;

// Narrow edge CTAs stack their four warps along M. For these CTAs A
// is always complete, while B and C need column bounds checks.
template<Schedule S, bool Full, bool VecA, bool VecB, bool MFirst = false, int EdgeCols = 0>
__device__ __forceinline__ void computeTile(const float* __restrict__ A,
                                            const float* __restrict__ B,
                                            float* __restrict__ C, int M, int N, int K,
                                            Stage<blockRows<S>>* tiles) {
    constexpr int WarpRows = EdgeCols ? 1 : kRows;
    constexpr int WarpCols = EdgeCols ? EdgeCols : kCols;
    constexpr bool fullA = Full || EdgeCols != 0;
    constexpr int Rows = blockRows<S>;
    constexpr bool reuse = S == Schedule::Fragments || S == Schedule::Combined;
    using Registers = std::conditional_t<reuse, ReusedOperands, Operands<WarpRows, WarpCols>>;
    constexpr int warpsN = WarpRows == 1 ? 1 : kWarpsN;
    const int tid = threadIdx.x;
    const int warp_m = (tid / 32 / warpsN) * (16 * WarpRows);
    const int warp_n = (tid / 32 % warpsN) * (16 * WarpCols);
    const int base_m = (MFirst ? blockIdx.x : blockIdx.y) * Rows;
    const int base_n = (MFirst ? blockIdx.y : blockIdx.x) * kBlockN;
    // The FP32 inputs need arithmetic before they can be stored as BF16.
    // Issue ordinary vector loads early and keep them in registers.
    Prefetch<Rows> pending;
    if (K > 0) {
        prefetch<Full, VecA, VecB, fullA>(pending, A, B, M, N, K, 0, base_m, base_n);
        publish(pending, tiles[0]);
    }
    WarpAccum<WarpRows, WarpCols> acc{};

    int current = 0;
    __syncthreads();
    if (kBlockK < K) prefetch<Full, VecA, VecB, fullA>(pending, A, B, M, N, K, kBlockK, base_m, base_n);
    #pragma unroll 1
    for (int k = kBlockK; k < K; k += kBlockK) {
        Registers frag;
        publish(pending, tiles[current ^ 1]);
        if constexpr (reuse)
            frag.readAndCorrect(tiles[current], warp_m, warp_n, acc);
        else
            frag.read(tiles[current], warp_m, warp_n);

        if constexpr (S == Schedule::Mma) {
            // Start the top Al*Bh row before the next global loads. All
            // inputs are already in registers, so the rest can cross the
            // existing CTA barrier without extending shared tile lifetimes.
            frag.template beginCorrection<0>(acc);
            if (k + kBlockK < K)
                prefetch<Full, VecA, VecB, fullA>(pending, A, B, M, N, K, k + kBlockK, base_m, base_n);
            __syncthreads();
            frag.finishScheduled(acc);
        } else if constexpr (S == Schedule::Staggered) {
            // Even and odd warps swap instruction order on every K step.
            // Both pairs still load, split and compute their own outputs.
            const bool mainFirst = ((tid / 32) & 1) == current;
            if (mainFirst) frag.template accumulate<true, false>(acc);
            if (k + kBlockK < K)
                prefetch<Full, VecA, VecB, fullA>(pending, A, B, M, N, K, k + kBlockK, base_m, base_n);
            if (!mainFirst) frag.template accumulate<true, false>(acc);

            // All four warps have released the old slot and filled the new
            // one. Residual products only need the register fragments.
            __syncthreads();
            frag.template accumulate<false, true>(acc);
        } else {
            if (k + kBlockK < K)
                prefetch<Full, VecA, VecB, fullA>(pending, A, B, M, N, K, k + kBlockK, base_m, base_n);
            __syncthreads();
            frag.accumulate(acc);
        }
        current ^= 1;
    }
    // Drain the last tile. With K=0 the accumulators stay zero.
    if (K > 0) {
        Registers frag;
        if constexpr (reuse)
            frag.readAndCorrect(tiles[current], warp_m, warp_n, acc);
        else
            frag.read(tiles[current], warp_m, warp_n);
        frag.accumulate(acc);
    }

    // Each lane owns two adjacent columns in each of two rows eight apart.
    const int row0 = base_m + warp_m + (tid % 32) / 4;
    const int col0 = base_n + warp_n + (tid % 4) * 2;
    #pragma unroll
    for (int i = 0; i < WarpRows; ++i) {
        #pragma unroll
        for (int j = 0; j < WarpCols; ++j) {
            const auto& a = acc.main[i][j].x;
            const auto& b = acc.correction[i][j].x;
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const int row = row0 + 16 * i + (z % 4) * 4;
                const int col = col0 + 16 * j + (z / 4) * 8;
                const size_t offset = static_cast<size_t>(row) * N + col;
                const float2 val = make_float2(a[z] + b[z], a[z + 1] + b[z + 1]);
                if constexpr (Full && VecB) {
                    *reinterpret_cast<float2*>(C + offset) = val;
                } else if (row < M && col < N) {
                    C[offset] = val.x;
                    if (col + 1 < N) C[offset + 1] = val.y;
                }
            }
        }
    }
}

template<Schedule S, bool Full, bool VecA, bool VecB>
__device__ __forceinline__ void runTile(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ Stage<blockRows<S>> tiles[2];
    computeTile<S, Full, VecA, VecB>(A, B, C, M, N, K, tiles);
}

// Aim for four resident blocks on sm_86 for the aligned path. Allow more
// registers for bounds checks and scalar tails to avoid local-memory spills.
template<bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(kThreads, Full ? 4 : 3)
advance_bf16x3_prefetch_kernel(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int M, int N, int K) {
    runTile<Schedule::Prefetch, Full, VecA, VecB>(A, B, C, M, N, K);
}

template<bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(kThreads, Full ? 4 : 3)
advance_bf16x3_mma_kernel(const float* __restrict__ A,
                          const float* __restrict__ B,
                          float* __restrict__ C,
                          int M, int N, int K) {
    runTile<Schedule::Mma, Full, VecA, VecB>(A, B, C, M, N, K);
}

// One launch, one uniform decision per CTA. Interior CTAs keep the
// full MMA loop. Narrow edges stack four 16-row warps along M, reducing
// the work to one, two or three 16-column fragments per warp.
template<bool VecB, bool MFirst>
__global__ void __launch_bounds__(kThreads, 3)
advance_bf16x3_tail_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // The branches are CTA-uniform and share a single double buffer.
    __shared__ Stage<kBlockM> tiles[2];
    const bool interior = MFirst ? blockIdx.y + 1 < gridDim.y : blockIdx.x + 1 < gridDim.x;
    if (interior) {
        computeTile<Schedule::Mma, true, true, VecB, MFirst>(A, B, C, M, N, K, tiles);
    } else if constexpr (MFirst) {
        const int width = N % kBlockN;
        if (width <= 16)
            computeTile<Schedule::Mma, false, true, VecB, true, 1>(A, B, C, M, N, K, tiles);
        else if (width <= 32)
            computeTile<Schedule::Mma, false, true, VecB, true, 2>(A, B, C, M, N, K, tiles);
        else
            computeTile<Schedule::Mma, false, true, VecB, true, 3>(A, B, C, M, N, K, tiles);
    } else {
        // A 49-63 column edge still needs all four fragment columns.
        // Keep the original guarded prefetch schedule for that CTA.
        computeTile<Schedule::Prefetch, false, true, VecB>(A, B, C, M, N, K, tiles);
    }
}

template<bool MFirst>
void launchTail(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
    const int mTiles = M / kBlockM, nTiles = N / kBlockN + 1;
    const dim3 grid(MFirst ? mTiles : nTiles, MFirst ? nTiles : mTiles);
    // A float2 output store also needs an aligned C and an even stride.
    const bool vector = N % 4 == 0 && reinterpret_cast<uintptr_t>(B) % alignof(float4) == 0 &&
                        reinterpret_cast<uintptr_t>(C) % alignof(float2) == 0;
    if (vector)
        advance_bf16x3_tail_kernel<true, MFirst><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else
        advance_bf16x3_tail_kernel<false, MFirst><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
}

// Staggering extends operand lifetimes. Leave register headroom on sm_86.
template<bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(kThreads, 3)
advance_bf16x3_staggered_kernel(const float* __restrict__ A,
                                const float* __restrict__ B,
                                float* __restrict__ C,
                                int M, int N, int K) {
    runTile<Schedule::Staggered, Full, VecA, VecB>(A, B, C, M, N, K);
}

// The larger CTA uses eight warps. Keep the aligned launch target at
// 16 resident warps for all variants, with extra room for guarded loads.
template<Schedule S, bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(Prefetch<blockRows<S>>::threads,
                                  blockRows<S> == 128 ? (Full ? 2 : 1) : (Full ? 4 : 3))
advance_bf16x3_blocked_kernel(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__ C, int M, int N, int K) {
    runTile<S, Full, VecA, VecB>(A, B, C, M, N, K);
}

template<Schedule S, bool Full, bool VecA, bool VecB>
void launchTile(dim3 grid, cudaStream_t stream, const float* A, const float* B,
                float* C, int M, int N, int K) {
    if constexpr (S == Schedule::Staggered)
        advance_bf16x3_staggered_kernel<Full, VecA, VecB><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if constexpr (S == Schedule::Mma)
        advance_bf16x3_mma_kernel<Full, VecA, VecB><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if constexpr (S == Schedule::Prefetch)
        advance_bf16x3_prefetch_kernel<Full, VecA, VecB><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else
        advance_bf16x3_blocked_kernel<S, Full, VecA, VecB>
            <<<grid, Prefetch<blockRows<S>>::threads, 0, stream>>>(A, B, C, M, N, K);
}

template<Schedule S>
void dispatch(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + blockRows<S> - 1) / blockRows<S>);
    const bool vecA = K % 4 == 0 && reinterpret_cast<uintptr_t>(A) % alignof(float4) == 0;
    const bool vecB = N % 4 == 0 && reinterpret_cast<uintptr_t>(B) % alignof(float4) == 0;
    const bool vecC = reinterpret_cast<uintptr_t>(C) % alignof(float2) == 0;
    if (vecA && vecB && vecC && M % blockRows<S> == 0 && N % kBlockN == 0 && K % kBlockK == 0)
        launchTile<S, true, true, true>(grid, stream, A, B, C, M, N, K);
    else if (vecA && vecB)
        launchTile<S, false, true, true>(grid, stream, A, B, C, M, N, K);
    else if (vecA)
        launchTile<S, false, true, false>(grid, stream, A, B, C, M, N, K);
    else if (vecB)
        launchTile<S, false, false, true>(grid, stream, A, B, C, M, N, K);
    else
        launchTile<S, false, false, false>(grid, stream, A, B, C, M, N, K);
}

}  // namespace

void launch_sgemm_advance_prefetch(const float* A, const float* B, float* C,
                                   int M, int N, int K, cudaStream_t stream) {
    dispatch<Schedule::Prefetch>(A, B, C, M, N, K, stream);
}

void launch_sgemm_advance_staggered(const float* A, const float* B, float* C,
                                    int M, int N, int K, cudaStream_t stream) {
    dispatch<Schedule::Staggered>(A, B, C, M, N, K, stream);
}

void launch_sgemm_advance_fragments(const float* A, const float* B, float* C,
                                    int M, int N, int K, cudaStream_t stream) {
    dispatch<Schedule::Fragments>(A, B, C, M, N, K, stream);
}

void launch_sgemm_advance_split(const float* A, const float* B, float* C,
                                    int M, int N, int K, cudaStream_t stream) {
    dispatch<Schedule::Split>(A, B, C, M, N, K, stream);
}

void launch_sgemm_advance_combined(const float* A, const float* B, float* C,
                                    int M, int N, int K, cudaStream_t stream) {
    dispatch<Schedule::Combined>(A, B, C, M, N, K, stream);
}

void launch_sgemm_advance_mma(const float* A, const float* B, float* C,
                              int M, int N, int K, cudaStream_t stream) {
    dispatch<Schedule::Mma>(A, B, C, M, N, K, stream);
}

void launch_sgemm_advance_tail(const float* A, const float* B, float* C,
                               int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const int width = N % kBlockN;
    // The N-only path assumes complete A tiles at every K step.
    if (!width || M % kBlockM || K % kBlockK || K == 0 ||
        reinterpret_cast<uintptr_t>(A) % alignof(float4) != 0) {
        dispatch<Schedule::Mma>(A, B, C, M, N, K, stream);
    } else if (width <= 48) {
        launchTail<true>(A, B, C, M, N, K, stream);
    } else {
        launchTail<false>(A, B, C, M, N, K, stream);
    }
}

}  // namespace cuda_op_lab::sgemm
