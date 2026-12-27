#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "attention_reference.h"

namespace {

using cuda_op_lab::flash_attention::AttentionShape;
using cuda_op_lab::flash_attention::attention_flops;
using namespace cuda_op_lab::flash_attention::benchmark;
using cuda_op_lab::flash_attention::FusedRowInfo;
using cuda_op_lab::flash_attention::fused_row_supported;
using cuda_op_lab::flash_attention::launch_attention_fused_row;
using cuda_op_lab::flash_attention::launch_attention_unfused;
using cuda_op_lab::flash_attention::query_fused_row;
using cuda_op_lab::flash_attention::unfused_workspace_bytes;
using cuda_op_lab::flash_attention::FusedTilingInfo;
using cuda_op_lab::flash_attention::launch_attention_fusedtiling;
using cuda_op_lab::flash_attention::query_fused_tiling;
using cuda_op_lab::flash_attention::fused_tiling_hbm_bytes;
using cuda_op_lab::flash_attention::launch_attention_fusedtiling_v2b;
using cuda_op_lab::flash_attention::query_fused_tiling_v2b;
using cuda_op_lab::flash_attention::fused_tiling_v2b_hbm_bytes;
using cuda_op_lab::flash_attention::launch_attention_tensorcore_v3;
using cuda_op_lab::flash_attention::tensorcore_v3_supported;
using cuda_op_lab::flash_attention::tensorcore_v3_hbm_bytes;
using cuda_op_lab::flash_attention::launch_attention_tensorcore_v3b;
using cuda_op_lab::flash_attention::tensorcore_v3b_supported;
using cuda_op_lab::flash_attention::tensorcore_v3b_hbm_bytes;

constexpr int kWarmupIters = 3;
constexpr int kTimedIters = 10;

// CPU reference cases
constexpr int kAccuracyBatch = 1;
constexpr int kAccuracyHeads = 2;

// Exercise both sides of the 32- and 64-row K/V tile boundaries, plus
// multiple query tiles with a partial tail.
const std::vector<int> kAccuracySeqs = {1, 31, 32, 33, 63, 64, 65, 129, 256};

// the upper bound of the memory size(on 3070Ti)
constexpr size_t kMaxWorkspaceBytes = 1ull << 30;  // 1 GB

#define CUDA_CHECK(expr)                                                                                       \
    do{                                                                                                        \
        const cudaError_t status = (expr);                                                                     \
        if (status != cudaSuccess)                                                                             \
        {                                                                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(status), __FILE__, __LINE__);  \
            std::exit(EXIT_FAILURE);                                                                           \
        }                                                                                                      \
    } while (0)

// case struct
struct Case
{
    AttentionShape shape;
    bool causal;
    const char* note;
};

// case filling, N represent sequence_length
// N small, show fixed expense; N large, show looping expense
const std::vector<Case> kCases = {
    {{4, 8, 512, 64}, false, "short prompt, dense"},
    {{4, 8, 512, 64}, true, "short prompt, causal"},
    {{2, 8, 2048, 64}, false, "llama-2 context, dense"},
    {{2, 8, 2048, 64}, true, "llama-2 context, causal"},
    {{1, 8, 2048, 128}, true, "llama-7b head_dim, causal"},
    {{1, 8, 4096, 64}, true, "llama-2 max context, causal"},
};

// get DRAM memory traffic
double qkvo_bytes(const AttentionShape& shape)
{
    // Q, K, V read once and O written once, all bf16.
    return 4.0 * shape.batch * shape.heads * shape.seq_len * shape.head_dim * sizeof(__nv_bfloat16);
}

// basline
double unfused_score_bytes(const AttentionShape& shape)
{
    return 5.0 * shape.batch * shape.heads * static_cast<double>(shape.seq_len) * shape.seq_len * sizeof(float);
}

// same handle of each kernel
float time_iterations(void (*body)(void*), void* context)
{
    for (int iter = 0; iter < kWarmupIters; ++iter) body(context);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < kTimedIters; ++iter) body(context);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return elapsed_ms / static_cast<float>(kTimedIters);
}

void run_unfused(void* context)
{
    Buffers& buffers = *static_cast<Buffers*>(context);
    launch_attention_unfused(buffers.q, buffers.k, buffers.v, buffers.o, buffers.workspace, buffers.shape, buffers.causal, nullptr);
}

void run_fused_row(void* context)
{
    Buffers& buffers = *static_cast<Buffers*>(context);
    launch_attention_fused_row(buffers.q, buffers.k, buffers.v, buffers.o, buffers.shape, buffers.causal, nullptr);
}

void run_fused_tiling(void* context)
{
    Buffers& buffers = *static_cast<Buffers*>(context);
    launch_attention_fusedtiling(buffers.q, buffers.k, buffers.v, buffers.o, buffers.shape, buffers.causal, nullptr);
}

void run_fused_tiling_v2b(void* context)
{
    Buffers& buffers = *static_cast<Buffers*>(context);
    launch_attention_fusedtiling_v2b(buffers.q, buffers.k, buffers.v, buffers.o, buffers.shape, buffers.causal, nullptr);
}

void run_tensorcore_v3(void* context)
{
    Buffers& buffers = *static_cast<Buffers*>(context);
    launch_attention_tensorcore_v3(buffers.q, buffers.k, buffers.v, buffers.o, buffers.shape, buffers.causal, nullptr);
}

void run_tensorcore_v3b(void* context)
{
    Buffers& buffers = *static_cast<Buffers*>(context);
    launch_attention_tensorcore_v3b(buffers.q, buffers.k, buffers.v, buffers.o, buffers.shape, buffers.causal, nullptr);
}

// One registry for the accuracy section, so a new kernel is added in one place.
struct Entry
{
    const char* name;
    void (*func)(void*);
    bool (*supported)(int);
};

const Entry kEntries[] = {
    {"v0_unfused", run_unfused, [](int){ return true; }},
    {"v1_fused_row", run_fused_row, fused_row_supported},
    {"v2a_fused_tiled", run_fused_tiling, [](int head_dim){ return head_dim == 64 || head_dim == 128; }},
    {"v2b_fused_tiled", run_fused_tiling_v2b, [](int head_dim){ return head_dim == 64 || head_dim == 128; }},
    {"v3_tensorcore", run_tensorcore_v3, tensorcore_v3_supported},
    {"v3b_tensorcore", run_tensorcore_v3b, tensorcore_v3b_supported}
};

}  // namespace

int main()
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));

    std::printf("device: %s  (sm_%d%d)\n", props.name, props.major, props.minor);
    std::printf("dtype: bf16 storage, fp32 accumulate\n");
    std::printf("HBM GB is the algorithmic traffic, not a profiler reading: v0 includes the fp32 score matrix, fused kernels do not.\n");
    std::printf("accuracy: ulp is the pass/fail number, measured at the row scale (not per element -- attention output cancels), tolerance %.1f for every kernel including v3 and v3b\n\n", kUlpTolerance);

    // v1 configuration printing
    std::printf("v1 configuration (local_bytes must be 0, or the output accumulator spilled):\n");
    std::printf("  %10s %10s %8s %14s %8s %8s %12s\n", "head_dim", "block", "tile_n", "shared/block", "regs", "local", "blocks/SM");
    for (int head_dim : {64, 128})
    {
        const FusedRowInfo info = query_fused_row(head_dim);
        if (!info.supported)
        {
            std::printf("  %10d   unsupported\n", head_dim);
            continue;
        }
        std::printf("  %10d %10d %8d %12dB %8d %7dB %12d\n", head_dim, info.block_size, info.tile_n, info.shared_bytes_per_block, info.registers_per_thread, info.local_bytes_per_thread, info.max_blocks_per_sm);
    }
    std::printf("\n");

    // v2 configuration printing
    std::printf("v2 configuration (dynamic shared, bank-conflict-free K reads):\n");
    std::printf("  %10s %10s %8s %8s %14s %8s %8s %12s %12s\n", "head_dim", "block", "tile_kv", "q_rows", "shared/block", "regs", "local", "blocks/SM", "smem-capped");
    for (int head_dim : {64, 128}) {
        const FusedTilingInfo info = query_fused_tiling(head_dim);
        if (!info.supported) {
            std::printf("  %10d   unsupported\n", head_dim);
            continue;
        }
        std::printf("  %10d %10d %8d %8d %12dB %8d %7dB %12d %12d\n",
                    head_dim, info.block_size, info.tile_kv, info.rows_per_block,
                    info.shared_bytes_per_block, info.registers_per_thread,
                    info.local_bytes_per_thread, info.max_blocks_per_sm,
                    info.shared_limited_blocks_per_sm);
    }
    {
        const FusedTilingInfo info = query_fused_tiling(64);
        std::printf("  shared budget: %d B/SM. smem-capped is that budget divided by shared/block;\n", info.device_shared_bytes_per_sm);
        std::printf("  if blocks/SM is lower, registers or the warp limit bind first.\n");
    }
    std::printf("\n");

    std::printf("v2b configuration (independent experiment baseline):\n");
    std::printf("  %10s %10s %8s %8s %14s %8s %8s %12s %12s\n", "head_dim", "block", "tile_kv", "q_rows", "shared/block", "regs", "local", "blocks/SM", "smem-capped");
    for (int head_dim : {64, 128}) {
        const FusedTilingInfo info = query_fused_tiling_v2b(head_dim);
        if (!info.supported) {
            std::printf("  %10d   unsupported\n", head_dim);
            continue;
        }
        std::printf("  %10d %10d %8d %8d %12dB %8d %7dB %12d %12d\n",
                    head_dim, info.block_size, info.tile_kv, info.rows_per_block,
                    info.shared_bytes_per_block, info.registers_per_thread,
                    info.local_bytes_per_thread, info.max_blocks_per_sm,
                    info.shared_limited_blocks_per_sm);
    }
    std::printf("\n");

    bool all_passed = true;

    {
        std::printf("accuracy check (batch=%d heads=%d, seq in {", kAccuracyBatch, kAccuracyHeads);
        for (size_t index = 0; index < kAccuracySeqs.size(); ++index)
            std::printf("%s%d", index == 0 ? "" : ",", kAccuracySeqs[index]);
        std::printf("}):\n");
        std::printf("  %-16s %8s %8s %6s %14s %10s\n", "kernel", "head_dim", "causal", "seq", "vs_double", "ulp");

        for (int head_dim : {64, 128})
        {
            for (bool causal : {false, true})
            {
                for (int seq_len : kAccuracySeqs)
                {
                    const AttentionShape shape{kAccuracyBatch, kAccuracyHeads, seq_len, head_dim};
                    const size_t count = static_cast<size_t>(shape.batch) * shape.heads * shape.seq_len * shape.head_dim;
                    const size_t bytes = count * sizeof(__nv_bfloat16);

                    std::vector<__nv_bfloat16> host_q(count);
                    std::vector<__nv_bfloat16> host_k(count);
                    std::vector<__nv_bfloat16> host_v(count);
                    std::vector<__nv_bfloat16> host_o(count);
                    std::vector<double> reference(count);

                    fill_normal(host_q, 11u);
                    fill_normal(host_k, 22u);
                    fill_normal(host_v, 33u);

                    reference_attention(host_q, host_k, host_v, reference, shape, causal);

                    __nv_bfloat16* device_q = nullptr;
                    __nv_bfloat16* device_k = nullptr;
                    __nv_bfloat16* device_v = nullptr;
                    __nv_bfloat16* device_o = nullptr;
                    float* workspace = nullptr;
                    CUDA_CHECK(cudaMalloc(&device_q, bytes));
                    CUDA_CHECK(cudaMalloc(&device_k, bytes));
                    CUDA_CHECK(cudaMalloc(&device_v, bytes));
                    CUDA_CHECK(cudaMalloc(&device_o, bytes));
                    CUDA_CHECK(cudaMalloc(&workspace, unfused_workspace_bytes(shape)));

                    CUDA_CHECK(cudaMemcpy(device_q, host_q.data(), bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(device_k, host_k.data(), bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(device_v, host_v.data(), bytes, cudaMemcpyHostToDevice));

                    Buffers buffers{device_q, device_k, device_v, device_o, workspace, shape, causal};

                    for (const Entry& entry : kEntries)
                    {
                        if (!entry.supported(head_dim))
                        {
                            std::fprintf(stderr, "%s unexpectedly unsupported for D=%d\n", entry.name, head_dim);
                            all_passed = false;
                            continue;
                        }

                        CUDA_CHECK(cudaMemset(device_o, 0xff, bytes));
                        entry.func(&buffers);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        CUDA_CHECK(cudaMemcpy(host_o.data(), device_o, bytes, cudaMemcpyDeviceToHost));

                        const Accuracy accuracy = compare(host_o, reference, shape);
                        std::printf("  %-16s %8d %8s %6d %14.6e %10.2f", entry.name, head_dim, causal ? "yes" : "no", seq_len, accuracy.vs_double, accuracy.ulp);
                        if (!accuracy.passed())
                        {
                            std::printf("   FAIL");
                            all_passed = false;
                        }
                        std::printf("\n");
                    }

                    CUDA_CHECK(cudaFree(device_q));
                    CUDA_CHECK(cudaFree(device_k));
                    CUDA_CHECK(cudaFree(device_v));
                    CUDA_CHECK(cudaFree(device_o));
                    CUDA_CHECK(cudaFree(workspace));
                }
            }
        }
        std::printf("\n");
    }

    // Performance
    for (const Case& item : kCases)
    {
        const AttentionShape& shape = item.shape;
        const size_t count = static_cast<size_t>(shape.batch) * shape.heads * shape.seq_len * shape.head_dim;
        const size_t bytes = count * sizeof(__nv_bfloat16);

        std::vector<__nv_bfloat16> host_input(count);

        __nv_bfloat16* device_q = nullptr;
        __nv_bfloat16* device_k = nullptr;
        __nv_bfloat16* device_v = nullptr;
        __nv_bfloat16* device_o = nullptr;
        CUDA_CHECK(cudaMalloc(&device_q, bytes));
        CUDA_CHECK(cudaMalloc(&device_k, bytes));
        CUDA_CHECK(cudaMalloc(&device_v, bytes));
        CUDA_CHECK(cudaMalloc(&device_o, bytes));

        fill_normal(host_input, 11u);
        CUDA_CHECK(cudaMemcpy(device_q, host_input.data(), bytes, cudaMemcpyHostToDevice));
        fill_normal(host_input, 22u);
        CUDA_CHECK(cudaMemcpy(device_k, host_input.data(), bytes, cudaMemcpyHostToDevice));
        fill_normal(host_input, 33u);
        CUDA_CHECK(cudaMemcpy(device_v, host_input.data(), bytes, cudaMemcpyHostToDevice));

        const size_t workspace_bytes = unfused_workspace_bytes(shape);
        const bool run_v0 = workspace_bytes <= kMaxWorkspaceBytes;

        float* workspace = nullptr;
        if (run_v0) CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));

        Buffers buffers{device_q, device_k, device_v, device_o, workspace, shape, item.causal};

        const double flops = attention_flops(shape, item.causal);

        std::printf("batch=%d heads=%d seq=%d head_dim=%d causal=%s (%s)\n", shape.batch, shape.heads, shape.seq_len, shape.head_dim, item.causal ? "yes" : "no", item.note);
        std::printf("  %-16s %10s %10s %10s %10s\n", "kernel", "ms", "TFLOPS", "HBM GB", "speedup");

        float baseline_ms = 0.0f;

        if (run_v0)
        {
            baseline_ms = time_iterations(run_unfused, &buffers);
            const double gb = (qkvo_bytes(shape) + unfused_score_bytes(shape)) / 1.0e9;
            std::printf("  %-16s %10.3f %10.2f %10.3f %10s\n", "v0_unfused", baseline_ms, flops / (baseline_ms / 1.0e3) / 1.0e12, gb, "1.00x");
        }
        else
        {
            std::printf("  %-16s %10s %10s %10.3f %10s   (workspace %.1f GB exceeds the %.1f GB cap)\n", "v0_unfused", "-", "-", (qkvo_bytes(shape) + unfused_score_bytes(shape)) / 1.0e9, "-", workspace_bytes / 1.0e9, kMaxWorkspaceBytes / 1.0e9);
        }

        if (fused_row_supported(shape.head_dim))
        {
            const float ms = time_iterations(run_fused_row, &buffers);
            const double kv_reread = 2.0 * shape.batch * shape.heads * static_cast<double>(shape.seq_len) * shape.seq_len * shape.head_dim * sizeof(__nv_bfloat16) * (item.causal ? 0.5 : 1.0);
            const double gb = (qkvo_bytes(shape) + kv_reread) / 1.0e9;

            std::printf("  %-16s %10.3f %10.2f %10.3f", "v1_fused_row", ms, flops / (ms / 1.0e3) / 1.0e12, gb);
            if (run_v0) std::printf(" %9.2fx\n", baseline_ms / ms);
            else std::printf(" %10s\n", "-");
        }

        if (shape.head_dim == 64 || shape.head_dim == 128)
        {
            const float ms = time_iterations(run_fused_tiling, &buffers);
            // v2 shares each K/V tile across the 8 query rows in a block, so the
            // re-read is 1/8 of v1's -- it cannot reuse v1's per-row formula.
            const double gb = fused_tiling_hbm_bytes(shape, item.causal) / 1.0e9;

            std::printf("  %-16s %10.3f %10.2f %10.3f", "v2a_fused_tiled", ms, flops / (ms / 1.0e3) / 1.0e12, gb);
            if (run_v0) std::printf(" %9.2fx\n", baseline_ms / ms);
            else std::printf(" %10s\n", "-");

            const float ms_v2b = time_iterations(run_fused_tiling_v2b, &buffers);
            const double gb_v2b = fused_tiling_v2b_hbm_bytes(shape, item.causal) / 1.0e9;
            std::printf("  %-16s %10.3f %10.2f %10.3f", "v2b_fused_tiled", ms_v2b, flops / (ms_v2b / 1.0e3) / 1.0e12, gb_v2b);
            if (run_v0) std::printf(" %9.2fx\n", baseline_ms / ms_v2b);
            else std::printf(" %10s\n", "-");
        }

        if (tensorcore_v3_supported(shape.head_dim))
        {
            const float ms = time_iterations(run_tensorcore_v3, &buffers);
            const double gb = tensorcore_v3_hbm_bytes(shape, item.causal) / 1.0e9;

            std::printf("  %-16s %10.3f %10.2f %10.3f", "v3_tensorcore", ms, flops / (ms / 1.0e3) / 1.0e12, gb);
            if (run_v0) std::printf(" %9.2fx\n", baseline_ms / ms);
            else std::printf(" %10s\n", "-");
        }

        if (tensorcore_v3b_supported(shape.head_dim))
        {
            const float ms = time_iterations(run_tensorcore_v3b, &buffers);
            const double gb = tensorcore_v3b_hbm_bytes(shape, item.causal) / 1.0e9;

            std::printf("  %-16s %10.3f %10.2f %10.3f", "v3b_tensorcore", ms, flops / (ms / 1.0e3) / 1.0e12, gb);
            if (run_v0) std::printf(" %9.2fx\n", baseline_ms / ms);
            else std::printf(" %10s\n", "-");
        }

        std::printf("\n");

        CUDA_CHECK(cudaFree(device_q));
        CUDA_CHECK(cudaFree(device_k));
        CUDA_CHECK(cudaFree(device_v));
        CUDA_CHECK(cudaFree(device_o));
        if (run_v0) CUDA_CHECK(cudaFree(workspace));
    }

    if (!all_passed)
    {
        std::printf("FAILED: at least one kernel exceeded its bf16 ULP tolerance at the row scale, or produced a non-finite value.\n");
        return EXIT_FAILURE;
    }

    std::printf("all kernels within their bf16 ULP tolerance at the row scale.\n");
    return EXIT_SUCCESS;
}
