#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "../sgemm.h"

namespace cuda_op_lab::sgemm {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;
constexpr int kThreads = 256;

// Keep the original kernel as an independent control. A and B have eight
// extra BF16 elements per row: the 20- and 36-bank strides cycle through
// all eight 4-bank groups used by 16-byte WMMA row segments. The FP32
// epilogue uses a separate 72-float stride in the same scratch storage.
constexpr int lda = kBlockK + 8;
constexpr int ldb = kBlockN + 8;
constexpr int ldc = kBlockN + 8;
constexpr int inputBytes = 2 * (kBlockM * lda + kBlockK * ldb) * sizeof(__nv_bfloat16);
static_assert(kBlockM * ldc * sizeof(float) <= inputBytes);

__global__ void advance_bf16x3_padded_kernel(const float* __restrict__ A,
                                            const float* __restrict__ B,
                                            float* __restrict__ C,
                                            int M, int N, int K) {
    __shared__ __align__(32) unsigned char scratch[inputBytes];
    auto* a_hi = reinterpret_cast<__nv_bfloat16*>(scratch);
    auto* a_lo = a_hi + kBlockM * lda;
    auto* b_hi = a_lo + kBlockM * lda;
    auto* b_lo = b_hi + kBlockK * ldb;

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int warp_m = warp / 2;
    const int warp_n = (warp % 2) * 2;
    const int base_m = blockIdx.y * kBlockM;
    const int base_n = blockIdx.x * kBlockN;

    using namespace nvcuda;
    using BF = __nv_bfloat16;
    using AFrag = wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major>;
    using BFrag = wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::row_major>;
    using CFrag = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

    CFrag main0, main1, correction0, correction1;
    wmma::fill_fragment(main0, 0.0f);
    wmma::fill_fragment(main1, 0.0f);
    wmma::fill_fragment(correction0, 0.0f);
    wmma::fill_fragment(correction1, 0.0f);

    for (int k_base = 0; k_base < K; k_base += kBlockK) {
        // Coalesced FP32 input loads, split into BF16 high and residual parts.
        // Zero-fill invalid elements of edge tiles. Padding is never read.
        #pragma unroll
        for (int index = 2 * tid; index < kBlockM * kBlockK; index += 2 * kThreads) {
            // One warp stages two 16-pair rows of A. Pair rows four apart
            // so their bank ranges differ by 4 * 20 mod 32 = 16. Rotate
            // the low three row bits to cover each row exactly once.
            const int row = index / kBlockK;
            const int a_row = (row & ~7) | ((row & 1) << 2) | ((row & 6) >> 1);
            const int a_col = index % kBlockK;
            const int b_row = index / kBlockN;
            const int b_col = index % kBlockN;
            const int global_k_a = k_base + a_col;
            const int global_k_b = k_base + b_row;
            float2 av = make_float2(0.0f, 0.0f);
            float2 bv = make_float2(0.0f, 0.0f);
            if (base_m + a_row < M) {
                if (global_k_a + 1 < K && (K & 1) == 0)
                    av = *reinterpret_cast<const float2*>(&A[(base_m + a_row) * K + global_k_a]);
                else {
                    if (global_k_a < K) av.x = A[(base_m + a_row) * K + global_k_a];
                    if (global_k_a + 1 < K) av.y = A[(base_m + a_row) * K + global_k_a + 1];
                }
            }
            if (global_k_b < K) {
                if (base_n + b_col + 1 < N && (N & 1) == 0)
                    bv = *reinterpret_cast<const float2*>(&B[global_k_b * N + base_n + b_col]);
                else {
                    if (base_n + b_col < N) bv.x = B[global_k_b * N + base_n + b_col];
                    if (base_n + b_col + 1 < N) bv.y = B[global_k_b * N + base_n + b_col + 1];
                }
            }
            const __nv_bfloat162 ah = __float22bfloat162_rn(av);
            const __nv_bfloat162 bh = __float22bfloat162_rn(bv);
            const float2 a_high = __bfloat1622float2(ah);
            const float2 b_high = __bfloat1622float2(bh);
            const float2 a_residual = make_float2(av.x - a_high.x, av.y - a_high.y);
            const float2 b_residual = make_float2(bv.x - b_high.x, bv.y - b_high.y);
            const int a_pair = (a_row * lda + a_col) / 2;
            const int b_pair = (b_row * ldb + b_col) / 2;
            reinterpret_cast<__nv_bfloat162*>(a_hi)[a_pair] = ah;
            reinterpret_cast<__nv_bfloat162*>(a_lo)[a_pair] = __float22bfloat162_rn(a_residual);
            reinterpret_cast<__nv_bfloat162*>(b_hi)[b_pair] = bh;
            reinterpret_cast<__nv_bfloat162*>(b_lo)[b_pair] = __float22bfloat162_rn(b_residual);
        }
        __syncthreads();

        #pragma unroll
        for (int inner = 0; inner < kBlockK; inner += 16) {
            AFrag ah, al;
            BFrag bh0, bl0, bh1, bl1;
            const int a_offset = warp_m * 16 * lda + inner;
            const int b_offset0 = inner * ldb + warp_n * 16;
            const int b_offset1 = b_offset0 + 16;
            wmma::load_matrix_sync(ah, a_hi + a_offset, lda);
            wmma::load_matrix_sync(al, a_lo + a_offset, lda);
            wmma::load_matrix_sync(bh0, b_hi + b_offset0, ldb);
            wmma::load_matrix_sync(bl0, b_lo + b_offset0, ldb);
            wmma::load_matrix_sync(bh1, b_hi + b_offset1, ldb);
            wmma::load_matrix_sync(bl1, b_lo + b_offset1, ldb);

            // (Ahi + Alo)(Bhi + Blo), omitting only Alo*Blo.
            wmma::mma_sync(main0, ah, bh0, main0);
            wmma::mma_sync(main1, ah, bh1, main1);
            wmma::mma_sync(correction0, al, bh0, correction0);
            wmma::mma_sync(correction0, ah, bl0, correction0);
            wmma::mma_sync(correction1, al, bh1, correction1);
            wmma::mma_sync(correction1, ah, bl1, correction1);
        }
        __syncthreads();
    }

    // No warp reads the input tiles after this barrier. Reuse their storage
    // for a coalesced FP32 epilogue.
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < main0.num_elements; ++i) {
        main0.x[i] += correction0.x[i];
        main1.x[i] += correction1.x[i];
    }
    float* output = reinterpret_cast<float*>(scratch);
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
            C[(base_m + row) * N + base_n + col] = output[row * ldc + col];
    }
}

}  // namespace

void launch_sgemm_advance_padded(const float* A, const float* B, float* C,
                                 int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    // This library target is compiled for sm86.
    dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    advance_bf16x3_padded_kernel<<<grid, kThreads, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace cuda_op_lab::sgemm
