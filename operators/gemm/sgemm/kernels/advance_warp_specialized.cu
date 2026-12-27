#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstring>

#include "../sgemm.h"

namespace cuda_op_lab::sgemm {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
// Two 64x64x16 stages use 21 KiB together, versus 38 KiB for K=32.
// Each stage feeds exactly one MMA K step in the original reduction order.
constexpr int kBlockK = 16;
constexpr int lda = kBlockK + 8;
// Warp 0 produces both inputs. The other four warps own 32x32 output tiles.
constexpr int kRows = 2;  // 16x16 output fragments per warp along M
constexpr int kCols = 2;  // 16x16 output fragments per warp along N
constexpr int kWarpsN = kBlockN / (16 * kCols);
constexpr int kThreads = 32 + 32 * kWarpsN * (kBlockM / (16 * kRows));
constexpr int kGroups = kBlockM * kBlockK / (4 * 32);
static_assert(kBlockM == kBlockN && kThreads == 160);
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

struct __align__(32) Stage {
    BF ah[kBlockM][lda], al[kBlockM][lda];
    BF bh[kBlockK][ldb], bl[kBlockK][ldb];
};

static_assert(sizeof(Stage) == 10752);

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
    return make_float4(p[offset], col + 1 < stride ? p[offset + 1] : 0.0f,
                       col + 2 < stride ? p[offset + 2] : 0.0f,
                       col + 3 < stride ? p[offset + 3] : 0.0f);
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

// Named barriers count all 160 threads. Producer and consumers use different
// instructions, so these must be the non-aligned forms of barrier.*.
__device__ __forceinline__ void signal(int id) {
    asm volatile("barrier.arrive %0, %1;" :: "r"(id), "n"(kThreads) : "memory");
}

__device__ __forceinline__ void waitFor(int id) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "n"(kThreads) : "memory");
}

constexpr int kReady = 1;  // 1 and 2, one per slot
constexpr int kFree = 3;   // 3 and 4, one per slot

// Each producer lane handles eight float4 vectors from each input.
struct Batch {
    static constexpr int count = kGroups;
    float4 a[count], b[count];

    template<bool Full, bool VecA, bool VecB>
    __device__ __forceinline__ void load(const float* A, const float* B, int M, int N, int K,
                                         int k) {
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const int index = 4 * (threadIdx.x + i * 32);
            a[i] = loadFour<Full, VecA>(A, blockIdx.y * kBlockM + aRow(index),
                                        k + index % kBlockK, M, K);
            b[i] = loadFour<Full, VecB>(B, k + index / kBlockN,
                                        blockIdx.x * kBlockN + index % kBlockN, K, N);
        }
    }

    __device__ __forceinline__ void publish(Stage& tile) const {
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const int index = 4 * (threadIdx.x + i * 32);
            const int ar = aRow(index), ac = index % kBlockK;
            const int br = index / kBlockN, bc = index % kBlockN;
            splitFour(a[i], &tile.ah[ar][ac], &tile.al[ar][ac]);
            splitFour(b[i], &tile.bh[br][bc], &tile.bl[br][bc]);
        }
    }
};

template<bool Full, bool VecA, bool VecB>
__device__ __forceinline__ void produce(const float* A, const float* B, Stage* tiles,
                                        int M, int N, int K) {
    #pragma unroll 1
    for (int k = 0; k < K; k += kBlockK) {
        const int slot = (k / kBlockK) & 1;
        // The global loads are independent of the previous use of this
        // slot. Only the shared writes have to wait for the consumers.
        Batch pending;
        pending.load<Full, VecA, VecB>(A, B, M, N, K, k);
        if (k >= 2 * kBlockK) waitFor(kFree + slot);
        pending.publish(tiles[slot]);
        signal(kReady + slot);
    }
}

struct Accum {
    CFrag main[kRows][kCols], correction[kRows][kCols];
};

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

struct Operands {
    Fragment ah[kRows], al[kRows];
    Fragment bh[kCols], bl[kCols];

    __device__ __forceinline__ void read(const Stage& tile, int row, int col) {
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            loadMatrix<false>(ah[i], &tile.ah[row + i * 16][0], lda);
            loadMatrix<false>(al[i], &tile.al[row + i * 16][0], lda);
        }
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            loadMatrix<true>(bh[j], &tile.bh[0][col + j * 16], ldb);
            loadMatrix<true>(bl[j], &tile.bl[0][col + j * 16], ldb);
        }
    }

    __device__ __forceinline__ void accumulate(Accum& acc) const {
        #pragma unroll
        for (int i = 0; i < kRows; ++i) {
            #pragma unroll
            for (int j = 0; j < kCols; ++j) {
                auto& main = acc.main[i][j];
                auto& correction = acc.correction[i][j];
                mma(main, ah[i], bh[j]);
                mma(correction, al[i], bh[j]);
                mma(correction, ah[i], bl[j]);
            }
        }
    }
};

template<bool Full, bool VecA, bool VecB>
__global__ void __launch_bounds__(kThreads, 2)
advance_bf16x3_warp_specialized_kernel(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C,
                                       int M, int N, int K) {
    __shared__ Stage tiles[2];
    if (threadIdx.x < 32) {
        produce<Full, VecA, VecB>(A, B, tiles, M, N, K);
        return;
    }

    // The same ready ID cannot be reused until all consumers signal free.
    // The next free signal in turn requires the corresponding ready event.
    const int tid = threadIdx.x - 32;
    const int warp_m = (tid / 32 / kWarpsN) * (16 * kRows);
    const int warp_n = (tid / 32 % kWarpsN) * (16 * kCols);
    const int base_m = blockIdx.y * kBlockM;
    const int base_n = blockIdx.x * kBlockN;
    Accum acc{};
    #pragma unroll 1
    for (int k = 0; k < K; k += kBlockK) {
        const int slot = (k / kBlockK) & 1;
        waitFor(kReady + slot);
        Operands frag;
        frag.read(tiles[slot], warp_m, warp_n);
        // After ldmatrix the operands are warp-private. Release this slot
        // before MMA, and only if it will actually be reused.
        if (K - k > 2 * kBlockK) signal(kFree + slot);
        frag.accumulate(acc);
    }

    // Each lane owns two adjacent columns in each of two rows eight apart.
    const int row0 = base_m + warp_m + (tid % 32) / 4;
    const int col0 = base_n + warp_n + (tid % 4) * 2;
    #pragma unroll
    for (int i = 0; i < kRows; ++i) {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const auto& a = acc.main[i][j].x;
            const auto& b = acc.correction[i][j].x;
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const int row = row0 + 16 * i + (z % 4) * 4;
                const int col = col0 + 16 * j + (z / 4) * 8;
                const size_t offset = static_cast<size_t>(row) * N + col;
                const float2 val = make_float2(a[z] + b[z], a[z + 1] + b[z + 1]);
                if constexpr (Full) {
                    *reinterpret_cast<float2*>(C + offset) = val;
                } else if (row < M && col < N) {
                    C[offset] = val.x;
                    if (col + 1 < N) C[offset + 1] = val.y;
                }
            }
        }
    }
}

}  // namespace

void launch_sgemm_advance_warp_specialized(const float* A, const float* B, float* C,
                                           int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    const bool vecA = K % 4 == 0 && reinterpret_cast<uintptr_t>(A) % alignof(float4) == 0;
    const bool vecB = N % 4 == 0 && reinterpret_cast<uintptr_t>(B) % alignof(float4) == 0;
    const bool vecC = reinterpret_cast<uintptr_t>(C) % alignof(float2) == 0;
    if (vecA && vecB && vecC && M % kBlockM == 0 && N % kBlockN == 0 && K % kBlockK == 0)
        advance_bf16x3_warp_specialized_kernel<true, true, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecA && vecB)
        advance_bf16x3_warp_specialized_kernel<false, true, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecA)
        advance_bf16x3_warp_specialized_kernel<false, true, false><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else if (vecB)
        advance_bf16x3_warp_specialized_kernel<false, false, true><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
    else
        advance_bf16x3_warp_specialized_kernel<false, false, false><<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace cuda_op_lab::sgemm
