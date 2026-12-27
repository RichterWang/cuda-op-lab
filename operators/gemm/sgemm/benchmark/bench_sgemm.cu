#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "../sgemm.h"

namespace
{
void check_cuda(cudaError_t status, const char *where)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

void check_cublas(cublasStatus_t status, const char *where)
{
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(where) + " failed");
}

void sgemm_cpu_double(const float *a, const float *b, float *c, int m, int n, int k)
{
    for (int row = 0; row < m; ++row)
    {
        for (int col = 0; col < n; ++col)
        {
            double sum = 0.0;
            for (int inner = 0; inner < k; ++inner) sum += static_cast<double>(a[row * k + inner]) * static_cast<double>(b[inner * n + col]);
            c[row * n + col] = static_cast<float>(sum);
        }
    }
}

void cublas_sgemm_row_major(cublasHandle_t handle, const float *a, const float *b, float *c, int m, int n, int k)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // cuBLAS is col major；caculate C^T=B^T*A^T，equals to row major C=A*B
    check_cublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, n, a, k, &beta, c, n), "cublasSgemm");
}
} // namespace

// work flow: define -> check answer -> warmup -> get the time -> output -> release
int main()
{
    // matrix shape define
    // matrix size(256,384,320)
    // test if edge check work(?)
    constexpr int m = 1024;  
    constexpr int n = 512;
    constexpr int max_n = n + 63;  // Leave room for the N-tail comparisons below.
    constexpr int k = 2048;
    constexpr int warmup = 5;   // warmup iterations
    constexpr int iterations = 30; // timed iterations

    // input matrices, host memory
    std::vector<float> h_a(m * k);
    std::vector<float> h_b(k * max_n);
    // result for cpu,cublas, naive and shared memory kernel
    std::vector<float> h_cpu(m * n);
    std::vector<float> h_cublas(m * n);
    std::vector<float> h_naive(m * n);
    std::vector<float> h_shared_mem(m * n);
    std::vector<float> h_tile_reg(m * n);
    std::vector<float> h_vec_reg(m * n); 
    std::vector<float> h_double_buf(m * n);
    std::vector<float> h_async(m * n);
    std::vector<float> h_async_tile32(m * n);
    std::vector<float> h_advance(m * n), h_padded(m * n), h_pipeline(m * n), h_barrier(m * n), h_prefetch(m * n);
    std::vector<float> h_variant(m * n);

    // random generation of input matrix
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (float &value : h_a) value = distribution(generator);
    for (float &value : h_b) value = distribution(generator);

    sgemm_cpu_double(h_a.data(), h_b.data(), h_cpu.data(), m, n, k);

    // state of dvice ptr
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    cublasHandle_t handle = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;

    try
    { // cpy data from host to device
        check_cuda(cudaMalloc(&d_a, sizeof(float) * h_a.size()), "cudaMalloc(a)");
        check_cuda(cudaMalloc(&d_b, sizeof(float) * h_b.size()), "cudaMalloc(b)");
        check_cuda(cudaMalloc(&d_c, sizeof(float) * m * max_n), "cudaMalloc(c)");

        check_cuda(cudaMemcpy(d_a, h_a.data(), sizeof(float) * h_a.size(), cudaMemcpyHostToDevice), "copy a");
        check_cuda(cudaMemcpy(d_b, h_b.data(), sizeof(float) * h_b.size(), cudaMemcpyHostToDevice), "copy b");

        check_cublas(cublasCreate(&handle), "cublasCreate");

        cublas_sgemm_row_major(handle, d_a, d_b, d_c, m, n, k);
        check_cuda(cudaMemcpy(h_cublas.data(), d_c, sizeof(float) * h_cublas.size(), cudaMemcpyDeviceToHost), "copy c");

        // check the answer between cubals & cpu result
        float max_abs_error = 0.0f;
        float max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_cublas[index]); // fabs func get absolute value of float
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index])); // prepare for relative error
            max_abs_error = std::max(max_abs_error, abs_error);
            max_rel_error = std::max(max_rel_error, abs_error / denominator);
        }

        // naive result check
        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_naive.size()), "clear naive output");

        cuda_op_lab::sgemm::launch_sgemm_naive(d_a, d_b, d_c, m, n, k); // execute naive kernel

        check_cuda(cudaGetLastError(), "launch naive kernel");    // add sting followed to the front of error output
        check_cuda(cudaDeviceSynchronize(), "wait naive kernel"); // let cpu wait for gpu

        check_cuda(cudaMemcpy(h_naive.data(), d_c, sizeof(float) * h_naive.size(), cudaMemcpyDeviceToHost), "copy naive output");

        float naive_max_abs_error = 0.0f;
        float naive_max_rel_error = 0.0f;

        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_naive[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            naive_max_abs_error = std::max(naive_max_abs_error, abs_error);
            naive_max_rel_error = std::max(naive_max_rel_error, abs_error / denominator);
        }
        // end naive result check

        // shared mem result check
        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_shared_mem.size()), "clear shared-memory c");

        cuda_op_lab::sgemm::launch_sgemm_shared_mem(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "shared-memory kernel launch");
        check_cuda(cudaDeviceSynchronize(), "shared-memory kernel synchronize");

        check_cuda(cudaMemcpy(h_shared_mem.data(), d_c, sizeof(float) * h_shared_mem.size(), cudaMemcpyDeviceToHost), "copy shared-memory c");

        float shared_mem_max_abs_error = 0.0f;
        float shared_mem_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_shared_mem[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            shared_mem_max_abs_error = std::max(shared_mem_max_abs_error, abs_error);
            shared_mem_max_rel_error = std::max(shared_mem_max_rel_error, abs_error / denominator);
        }
        // end shared mem result check

        // shared memory add tile reg result check
        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_tile_reg.size()), "clear tiled reg c");

        cuda_op_lab::sgemm::launch_sgemm_register_tiled(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "shared-memory kernel launch");
        check_cuda(cudaDeviceSynchronize(), "shared-memory kernel synchronize");

        check_cuda(cudaMemcpy(h_tile_reg.data(), d_c, sizeof(float) * h_tile_reg.size(), cudaMemcpyDeviceToHost), "copy shared-memory c");

        float reg_tile_max_abs_error = 0.0f;
        float reg_tile_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_tile_reg[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            reg_tile_max_abs_error = std::max(reg_tile_max_abs_error, abs_error);
            reg_tile_max_rel_error = std::max(reg_tile_max_rel_error, abs_error / denominator);
        }
        // end shared memory add tile reg result check

        // vector access and register optimize result check
        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_vec_reg.size()), "clear vector reg c");

        cuda_op_lab::sgemm::launch_sgemm_vec_reg(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "vector registered kernel launch");
        check_cuda(cudaDeviceSynchronize(), "vector registered kernel synchronize");

        check_cuda(cudaMemcpy(h_vec_reg.data(), d_c, sizeof(float) * h_vec_reg.size(), cudaMemcpyDeviceToHost), "copy vector registered result c");

        float vec_reg_max_abs_error = 0.0f;
        float vec_reg_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_vec_reg[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            vec_reg_max_abs_error = std::max(vec_reg_max_abs_error, abs_error);
            vec_reg_max_rel_error = std::max(vec_reg_max_rel_error, abs_error / denominator);
        }
        // end vector access and register optimize result check

        // double buffering result check
        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_double_buf.size()), "clear doubele buffering c");

        cuda_op_lab::sgemm::launch_sgemm_double_buf(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "double buffering kernel launch");
        check_cuda(cudaDeviceSynchronize(), "double buffering kernel synchronize");

        check_cuda(cudaMemcpy(h_double_buf.data(), d_c, sizeof(float) * h_double_buf.size(), cudaMemcpyDeviceToHost), "copy double buffering result c");

        float double_buf_max_abs_error = 0.0f;
        float double_buf_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_double_buf[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            double_buf_max_abs_error = std::max(double_buf_max_abs_error, abs_error);
            double_buf_max_rel_error = std::max(double_buf_max_rel_error, abs_error / denominator);
        }
        // double buffering result check end

        // asynchronous result check
        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_async.size()), "clear asynchronous c");

        cuda_op_lab::sgemm::launch_sgemm_asynchronous(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "asynchronous kernel launch");
        check_cuda(cudaDeviceSynchronize(), "asynchronous kernel synchronize");

        check_cuda(cudaMemcpy(h_async.data(), d_c, sizeof(float) * h_async.size(), cudaMemcpyDeviceToHost), "copy asynchronous result c");

        float asynchronous_max_abs_error = 0.0f;
        float asynchronous_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_async[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            asynchronous_max_abs_error = std::max(asynchronous_max_abs_error, abs_error);
            asynchronous_max_rel_error = std::max(asynchronous_max_rel_error, abs_error / denominator);
        }
        // asynchronous result check end

        check_cuda(cudaMemset(d_c, 0, sizeof(float) * h_async_tile32.size()), "clear tile32 asynchronous c");
        cuda_op_lab::sgemm::launch_sgemm_asynchronous_tile32(d_a, d_b, d_c, m, n, k);
        check_cuda(cudaGetLastError(), "tile32 asynchronous kernel launch");
        check_cuda(cudaDeviceSynchronize(), "tile32 asynchronous kernel synchronize");
        check_cuda(cudaMemcpy(h_async_tile32.data(), d_c, sizeof(float) * h_async_tile32.size(), cudaMemcpyDeviceToHost), "copy tile32 asynchronous result");

        float tile32_max_abs_error = 0.0f;
        float tile32_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_async_tile32[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            tile32_max_abs_error = std::max(tile32_max_abs_error, abs_error);
            tile32_max_rel_error = std::max(tile32_max_rel_error, abs_error / denominator);
        }

        // A different shared layout must preserve every bit of the BF16x3 result.
        // Poison C before each launch so a missing store cannot reuse a prior value.
        auto check_bf16x3 = [&](auto launch, std::vector<float>& output) {
            const int cols = static_cast<int>(output.size() / m);
            check_cuda(cudaMemset(d_c, 0xff, output.size() * sizeof(float)), "poison BF16x3 output");
            launch(d_a, d_b, d_c, m, cols, k, nullptr);
            check_cuda(cudaGetLastError(), "BF16x3 launch");
            check_cuda(cudaMemcpy(output.data(), d_c, output.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copy BF16x3 result");
            for (float value : output)
                if (!std::isfinite(value)) throw std::runtime_error("non-finite BF16x3 result");
        };
        check_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance, h_advance);
        check_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_padded, h_padded);
        if (std::memcmp(h_advance.data(), h_padded.data(), h_advance.size() * sizeof(float)) != 0)
            throw std::runtime_error("padded BF16x3 differs from the original");

        check_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_pipeline, h_pipeline);
        if (std::memcmp(h_padded.data(), h_pipeline.data(), h_padded.size() * sizeof(float)) != 0)
            throw std::runtime_error("pipelined BF16x3 differs from padded");

        check_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_barrier, h_barrier);
        if (std::memcmp(h_pipeline.data(), h_barrier.data(), h_pipeline.size() * sizeof(float)) != 0)
            throw std::runtime_error("barrier-optimized BF16x3 differs from pipeline");

        check_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_prefetch, h_prefetch);
        if (std::memcmp(h_barrier.data(), h_prefetch.data(), h_barrier.size() * sizeof(float)) != 0)
            throw std::runtime_error("prefetched BF16x3 differs from barrier");

        auto check_variant = [&](auto launch, const char* error) {
            check_bf16x3(launch, h_variant);
            if (std::memcmp(h_prefetch.data(), h_variant.data(), h_prefetch.size() * sizeof(float)) != 0)
                throw std::runtime_error(error);
        };
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_warp_specialized,
                               "warp-specialized BF16x3 differs from prefetch");
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_staggered,
                               "staggered BF16x3 differs from prefetch");
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_fragments,
                               "fragments BF16x3 differs from prefetch");
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_split,
                               "split BF16x3 differs from prefetch");
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_combined,
                               "combined BF16x3 differs from prefetch");
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_mma,
                               "mma BF16x3 differs from prefetch");
        check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_tail,
                               "tail BF16x3 differs from prefetch");
        const char* choice = nullptr;
        auto automatic = [&](const float* a, const float* b, float* c, int rows, int cols,
                             int depth, cudaStream_t stream) {
            choice = cuda_op_lab::sgemm::launch_sgemm_advance_auto(a, b, c, rows, cols, depth, stream);
        };
        check_variant(automatic, "automatic BF16x3 differs from prefetch");

        float advance_max_abs_error = 0.0f;
        float advance_max_rel_error = 0.0f;
        for (size_t index = 0; index < h_cpu.size(); ++index)
        {
            const float abs_error = std::fabs(h_cpu[index] - h_advance[index]);
            const float denominator = std::max(1.0f, std::fabs(h_cpu[index]));
            advance_max_abs_error = std::max(advance_max_abs_error, abs_error);
            advance_max_rel_error = std::max(advance_max_rel_error, abs_error / denominator);
        }

        // warmup and caculate the time====================================================================================================
        // use cuda event to record time
        check_cuda(cudaEventCreate(&start), "create start event");
        check_cuda(cudaEventCreate(&stop), "create stop event");

        // cublas kernel warmup and timer
        for (int index = 0; index < warmup; ++index) cublas_sgemm_row_major(handle, d_a, d_b, d_c, m, n, k);
        
        check_cuda(cudaDeviceSynchronize(), "warmup synchronize");
        check_cuda(cudaEventRecord(start), "record cuBLAS start");

        for (int index = 0; index < iterations; ++index) cublas_sgemm_row_major(handle, d_a, d_b, d_c, m, n, k);

        check_cuda(cudaEventRecord(stop), "record cuBLAS stop");
        check_cuda(cudaEventSynchronize(stop), "wait cuBLAS stop");

        float cublas_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&cublas_elapsed_ms, start, stop), "cuBLAS elapsed time");

        const float cublas_average_ms = cublas_elapsed_ms / iterations;
        const double cublas_gflops = 2.0 * static_cast<double>(m) * n * k / (cublas_average_ms * 1.0e6);
        // end cubals timer

        // naive kernel warmup and timer
        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_naive(d_a, d_b, d_c, m, n, k);
        
        check_cuda(cudaGetLastError(), "naive warmup launch");
        check_cuda(cudaDeviceSynchronize(), "naive warmup synchronize");
        
        check_cuda(cudaEventRecord(start), "record naive start");

        for (int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_naive(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "naive timed launch");
        check_cuda(cudaEventRecord(stop), "record naive stop");
        check_cuda(cudaEventSynchronize(stop), "wait naive stop");
        // standard process: check launch error, get end point, wait for stop to finish

        float naive_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&naive_elapsed_ms, start, stop), "naive elapsed time");
        // caculate time from start to stop and store it to location ptr point to.

        const float naive_average_ms = naive_elapsed_ms / iterations;
        const double naive_gflops = 2.0 * static_cast<double>(m) * n * k / (naive_average_ms * 1.0e6);
        // end naive timer

        // shared mem kernel warmup and timer
        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_shared_mem(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "shared mem warmup launch");
        check_cuda(cudaDeviceSynchronize(), "shared mem warmup synchronize");
        
        check_cuda(cudaEventRecord(start), "record shared mem start");

        for(int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_shared_mem(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "shared-memory kernel launch");
        check_cuda(cudaEventRecord(stop), "record shared-memory stop");
        check_cuda(cudaEventSynchronize(stop), "wait shared-memory stop");

        float shared_mem_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&shared_mem_elapsed_ms, start, stop), "shared mem elapesd time");

        const float shared_mem_average_ms = shared_mem_elapsed_ms / iterations;
        const double shared_mem_gflops = 2.0 * static_cast<double>(m) * n * k / (shared_mem_average_ms * 1.0e6);
        // end shared_mem timer

        // reg tile kernel warmup and timer
        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_register_tiled(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "reg tile warmup launch");
        check_cuda(cudaDeviceSynchronize(), "reg tile warmup synchronize");
        
        check_cuda(cudaEventRecord(start), "record reg tile start");

        for(int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_register_tiled(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "reg tile kernel launch");
        check_cuda(cudaEventRecord(stop), "record reg tile stop");
        check_cuda(cudaEventSynchronize(stop), "wait reg tile stop");

        float reg_tile_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&reg_tile_elapsed_ms, start, stop), "reg tile elapesd time");

        const float reg_tile_average_ms = reg_tile_elapsed_ms / iterations;
        const double reg_tile_gflops = 2.0 * static_cast<double>(m) * n * k / (reg_tile_average_ms * 1.0e6);
        // end reg tile timer

        // vector access and register optimize kernel warmup and timer
        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_vec_reg(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "vec reg kernel warmup launch");
        check_cuda(cudaDeviceSynchronize(), "vec reg kernel warmup synchronize");
        
        check_cuda(cudaEventRecord(start), "record vector register start");

        for(int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_vec_reg(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "vector register kernel launch");
        check_cuda(cudaEventRecord(stop), "record vector register stop");
        check_cuda(cudaEventSynchronize(stop), "wait vector register stop");

        float vec_reg_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&vec_reg_elapsed_ms, start, stop), "vector register elapesd time");

        const float vec_reg_average_ms = vec_reg_elapsed_ms / iterations;
        const double vec_reg_gflops = 2.0 * static_cast<double>(m) * n * k / (vec_reg_average_ms * 1.0e6);
        // end vector register timer

        // double buffering warmup and timer
        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_double_buf(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "double buffering kernel warmup launch");
        check_cuda(cudaDeviceSynchronize(), "double buffering kernel warmup synchronize");
        
        check_cuda(cudaEventRecord(start), "record double buffering start");

        for(int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_double_buf(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "double buffering kernel launch");
        check_cuda(cudaEventRecord(stop), "double buffering register stop");
        check_cuda(cudaEventSynchronize(stop), "wait double buffering stop");

        float double_buf_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&double_buf_elapsed_ms, start, stop), "double buffering elapesd time");

        const float double_buf_average_ms = double_buf_elapsed_ms / iterations;
        const double double_buf_gflops = 2.0 * static_cast<double>(m) * n * k / (double_buf_average_ms * 1.0e6);
        // end double buffering timer

        // asynchronous warmup and timer
        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_asynchronous(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "asynchronous kernel warmup launch");
        check_cuda(cudaDeviceSynchronize(), "asynchronous kernel warmup synchronize");
        
        check_cuda(cudaEventRecord(start), "record asynchronous start");

        for(int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_asynchronous(d_a, d_b, d_c, m, n, k);

        check_cuda(cudaGetLastError(), "asynchronous kernel launch");
        check_cuda(cudaEventRecord(stop), "asynchronous register stop");
        check_cuda(cudaEventSynchronize(stop), "wait asynchronous stop");

        float asynchronous_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&asynchronous_elapsed_ms, start, stop), "double buffering elapesd time");

        const float asynchronous_average_ms = asynchronous_elapsed_ms / iterations;
        const double asynchronous_gflops = 2.0 * static_cast<double>(m) * n * k / (asynchronous_average_ms * 1.0e6);
        // end asychronous warmup and timer

        for (int index = 0; index < warmup; ++index) cuda_op_lab::sgemm::launch_sgemm_asynchronous_tile32(d_a, d_b, d_c, m, n, k);
        check_cuda(cudaGetLastError(), "tile32 asynchronous warmup launch");
        check_cuda(cudaDeviceSynchronize(), "tile32 asynchronous warmup synchronize");
        check_cuda(cudaEventRecord(start), "record tile32 asynchronous start");
        for (int index = 0; index < iterations; ++index) cuda_op_lab::sgemm::launch_sgemm_asynchronous_tile32(d_a, d_b, d_c, m, n, k);
        check_cuda(cudaGetLastError(), "tile32 asynchronous timed launch");
        check_cuda(cudaEventRecord(stop), "record tile32 asynchronous stop");
        check_cuda(cudaEventSynchronize(stop), "wait tile32 asynchronous stop");
        float tile32_elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&tile32_elapsed_ms, start, stop), "tile32 asynchronous elapsed time");
        const float tile32_average_ms = tile32_elapsed_ms / iterations;
        const double tile32_gflops = 2.0 * static_cast<double>(m) * n * k / (tile32_average_ms * 1.0e6);

        auto time_bf16x3 = [&](auto launch, int cols) {
            for (int i = 0; i < warmup; ++i) launch(d_a, d_b, d_c, m, cols, k, nullptr);
            check_cuda(cudaGetLastError(), "BF16x3 warmup");
            check_cuda(cudaDeviceSynchronize(), "BF16x3 warmup synchronize");
            check_cuda(cudaEventRecord(start), "record BF16x3 start");
            for (int i = 0; i < iterations; ++i) launch(d_a, d_b, d_c, m, cols, k, nullptr);
            check_cuda(cudaGetLastError(), "BF16x3 timed launch");
            check_cuda(cudaEventRecord(stop), "record BF16x3 stop");
            check_cuda(cudaEventSynchronize(stop), "wait BF16x3 stop");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, start, stop), "BF16x3 elapsed time");
            return ms / iterations;
        };
        const float advance_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance, n);
        const float padded_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_padded, n);
        const float pipeline_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_pipeline, n);
        const float barrier_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_barrier, n);
        const float prefetch_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_prefetch, n);
        const float ws_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_warp_specialized, n);
        const float staggered_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_staggered, n);
        const float fragments_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_fragments, n);
        const float split_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_split, n);
        const float combined_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_combined, n);
        const float mma_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_mma, n);
        const float tail_average_ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_tail, n);
        const float auto_average_ms = time_bf16x3(automatic, n);
        const double advance_gflops = 2.0 * static_cast<double>(m) * n * k / (advance_average_ms * 1.0e6);
        const double padded_gflops = 2.0 * static_cast<double>(m) * n * k / (padded_average_ms * 1.0e6);
        const double pipeline_gflops = 2.0 * static_cast<double>(m) * n * k / (pipeline_average_ms * 1.0e6);
        const double barrier_gflops = 2.0 * static_cast<double>(m) * n * k / (barrier_average_ms * 1.0e6);
        const double prefetch_gflops = 2.0 * static_cast<double>(m) * n * k / (prefetch_average_ms * 1.0e6);

        // cal relative percent
        const double naive_relative_percent = 100.0 * naive_gflops / cublas_gflops;
        const double shared_mem_relative_percent = 100.0 * shared_mem_gflops / cublas_gflops;
        const double reg_tile_relative_percent = 100.0 * reg_tile_gflops / cublas_gflops;
        const double vec_reg_relative_percent = 100.0 * vec_reg_gflops / cublas_gflops;
        const double double_buf_relative_percent = 100.0 * double_buf_gflops / cublas_gflops;
        const double asychronous_relative_percent = 100.0 * asynchronous_gflops / cublas_gflops;
        const double tile32_relative_percent = 100.0 * tile32_gflops / cublas_gflops;
        const double advance_relative_percent = 100.0 * advance_gflops / cublas_gflops;

        // result output ========================================================================================
        // basic
        std::printf("shape: M=%d N=%d K=%d\n", m, n, k);
        std::printf("max abs error: %.8e\n", max_abs_error);
        std::printf("max rel error: %.8e\n", max_rel_error);
        std::printf("cuBLAS: %.4f ms, %.2f GFLOPS\n", cublas_average_ms, cublas_gflops);

        // naive
        std::printf("naive:  %.4f ms, %.2f GFLOPS\n", naive_average_ms, naive_gflops);
        std::printf("naive / cuBLAS: %.2f%%\n", naive_relative_percent);
        std::printf("naive max abs error: %.8e\n", naive_max_abs_error);
        std::printf("naive max rel error: %.8e\n", naive_max_rel_error);

        // shared mem
        std::printf("shared-memory: %.4f ms, %.2f GFLOPS\n", shared_mem_average_ms, shared_mem_gflops);
        std::printf("shared-memory / cuBLAS: %.2f%%\n", shared_mem_relative_percent);
        std::printf("shared-memory max abs error: %.8e\n", shared_mem_max_abs_error);
        std::printf("shared-memory max rel error: %.8e\n", shared_mem_max_rel_error);

        // reg tile
        std::printf("tiled-register: %.4f ms, %.2f GFLOPS\n", reg_tile_average_ms, reg_tile_gflops);
        std::printf("tiled-register / cuBLAS: %.2f%%\n", reg_tile_relative_percent);
        std::printf("tiled-register max abs error: %.8e\n", reg_tile_max_abs_error);
        std::printf("tiled-register max rel error: %.8e\n", reg_tile_max_rel_error);

        // vertor register
        std::printf("vector-register: %.4f ms, %.2f GFLOPS\n", vec_reg_average_ms, vec_reg_gflops);
        std::printf("vector-register / cuBLAS: %.2f%%\n", vec_reg_relative_percent);
        std::printf("vector-register max abs error: %.8e\n", vec_reg_max_abs_error);
        std::printf("vector-register max rel error: %.8e\n", vec_reg_max_rel_error);

        // double buffering
        std::printf("double-buffering: %.4f ms, %.2f GFLOPS\n", double_buf_average_ms, double_buf_gflops);
        std::printf("double-buffering / cuBLAS: %.2f%%\n", double_buf_relative_percent);
        std::printf("double-buffering max abs error: %.8e\n", double_buf_max_abs_error);
        std::printf("double-buffering max rel error: %.8e\n", double_buf_max_rel_error);

        // asychronous
        std::printf("asynchronous: %.4f ms, %.2f GFLOPS\n", asynchronous_average_ms, asynchronous_gflops);
        std::printf("asynchronous / cuBLAS: %.2f%%\n", asychronous_relative_percent);
        std::printf("asynchronous max abs error: %.8e\n", asynchronous_max_abs_error);
        std::printf("asynchronous max rel error: %.8e\n", asynchronous_max_rel_error);        
        std::printf("asynchronous-tile32: %.4f ms, %.2f GFLOPS\n", tile32_average_ms, tile32_gflops);
        std::printf("asynchronous-tile32 / cuBLAS: %.2f%%\n", tile32_relative_percent);
        std::printf("asynchronous-tile32 max abs error: %.8e\n", tile32_max_abs_error);
        std::printf("asynchronous-tile32 max rel error: %.8e\n", tile32_max_rel_error);
        std::printf("advance-bf16x3: %.4f ms, %.2f GFLOPS\n", advance_average_ms, advance_gflops);
        std::printf("advance-bf16x3 / cuBLAS: %.2f%%\n", advance_relative_percent);
        std::printf("advance-bf16x3 max abs error: %.8e\n", advance_max_abs_error);
        std::printf("advance-bf16x3 max rel error: %.8e\n", advance_max_rel_error);
        std::printf("advance-bf16x3-padded: %.4f ms, %.2f GFLOPS\n", padded_average_ms, padded_gflops);
        std::printf("advance-bf16x3-padded / cuBLAS: %.2f%%\n", 100.0 * padded_gflops / cublas_gflops);
        std::printf("padded speedup vs advance-bf16x3: %.3fx (bitwise identical)\n",
                    advance_average_ms / padded_average_ms);
        std::printf("advance-bf16x3-pipeline: %.4f ms, %.2f GFLOPS\n", pipeline_average_ms, pipeline_gflops);
        std::printf("advance-bf16x3-pipeline / cuBLAS: %.2f%%\n", 100.0 * pipeline_gflops / cublas_gflops);
        std::printf("pipeline speedup vs padded: %.3fx (bitwise identical)\n",
                    padded_average_ms / pipeline_average_ms);
        std::printf("advance-bf16x3-barrier: %.4f ms, %.2f GFLOPS\n", barrier_average_ms, barrier_gflops);
        std::printf("advance-bf16x3-barrier / cuBLAS: %.2f%%\n", 100.0 * barrier_gflops / cublas_gflops);
        std::printf("barrier speedup vs pipeline: %.3fx (bitwise identical)\n",
                    pipeline_average_ms / barrier_average_ms);
        std::printf("advance-bf16x3-prefetch: %.4f ms, %.2f GFLOPS\n", prefetch_average_ms, prefetch_gflops);
        std::printf("advance-bf16x3-prefetch / cuBLAS: %.2f%%\n", 100.0 * prefetch_gflops / cublas_gflops);
        std::printf("prefetch speedup vs barrier: %.3fx (bitwise identical)\n",
                    barrier_average_ms / prefetch_average_ms);

        std::printf("ws speedup vs prefetch: %.3fx (bitwise identical)\n",
                    prefetch_average_ms / ws_average_ms);

        std::printf("staggered speedup vs prefetch: %.3fx (bitwise identical)\n",
                    prefetch_average_ms / staggered_average_ms);

        // Use one timing sample per row for all three comparisons.
        std::printf("\n%-24s %11s %10s %10s %10s %10s %12s %6s\n",
                    "Kernel", "ms", "TFLOPS", "%cuBLAS", "xNaive", "xPrefetch", "MaxScaledErr", "Check");
        auto print_row = [&](const char* name, float ms, float error) {
            const double tflops = 2.0 * m * n * k / (ms * 1.0e9);
            std::printf("%-24s %11.7f %10.4f %10.3f %10.4f %10.4f %12.5e %6s\n",
                        name, ms, tflops, 100.0 * cublas_average_ms / ms,
                        naive_average_ms / ms, prefetch_average_ms / ms,
                        error, error < 5.0e-4f ? "PASS" : "FAIL");
        };
        print_row("cuBLAS", cublas_average_ms, max_rel_error);
        print_row("Naive", naive_average_ms, naive_max_rel_error);
        print_row("Shared-memory", shared_mem_average_ms, shared_mem_max_rel_error);
        print_row("Register-tiled", reg_tile_average_ms, reg_tile_max_rel_error);
        print_row("Vector-register", vec_reg_average_ms, vec_reg_max_rel_error);
        print_row("Double-buffering", double_buf_average_ms, double_buf_max_rel_error);
        print_row("Asynchronous", asynchronous_average_ms, asynchronous_max_rel_error);
        print_row("Asynchronous-tile32", tile32_average_ms, tile32_max_rel_error);
        // The bitwise checks above make the same CPU error valid for all BF16x3 variants.
        print_row("BF16x3", advance_average_ms, advance_max_rel_error);
        print_row("BF16x3-Padded", padded_average_ms, advance_max_rel_error);
        print_row("BF16x3-Pipeline", pipeline_average_ms, advance_max_rel_error);
        print_row("BF16x3-Barrier", barrier_average_ms, advance_max_rel_error);
        print_row("BF16x3-Prefetch", prefetch_average_ms, advance_max_rel_error);
        print_row("BF16x3-WS", ws_average_ms, advance_max_rel_error);
        print_row("BF16x3-Staggered", staggered_average_ms, advance_max_rel_error);
        print_row("BF16x3-Fragments", fragments_average_ms, advance_max_rel_error);
        print_row("BF16x3-Split", split_average_ms, advance_max_rel_error);
        print_row("BF16x3-Combined", combined_average_ms, advance_max_rel_error);
        print_row("BF16x3-MMA", mma_average_ms, advance_max_rel_error);
        print_row("BF16x3-Tail", tail_average_ms, advance_max_rel_error);
        print_row("BF16x3-Auto", auto_average_ms, advance_max_rel_error);
        std::printf("Auto selected %s for %d x %d x %d\n", choice, m, n, k);

        // Only the four variable-shape candidates participate in the
        // dispatch comparison. Rotate their timing order to reduce clock bias.
        std::printf("\nBF16x3 dispatch (M=%d, K=%d), bitwise checked against MMA, median ms\n", m, k);
        std::printf("%6s %10s %10s %10s %10s %10s %10s %10s %10s %10s\n",
                    "N", "cuBLAS", "Prefetch", "MMA", "Split", "Tail", "Choice", "Auto", "%cuBLAS", "%Best");
        auto blas = [&](const float* a, const float* b, float* c, int rows, int cols,
                        int depth, cudaStream_t) {
            cublas_sgemm_row_major(handle, a, b, c, rows, cols, depth);
        };
        for (int cols : {n / 2, n, n + 1, n + 4, n + 17, n + 33, n + 49, max_n}) {
            h_prefetch.resize(m * cols);
            h_variant.resize(m * cols);
            check_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_mma, h_prefetch);
            check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_tail, "Tail differs from MMA");
            check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_prefetch, "Prefetch differs from MMA");
            check_variant(cuda_op_lab::sgemm::launch_sgemm_advance_split, "Split differs from MMA");
            check_variant(automatic, "Auto differs from MMA");
            enum { Blas, Prefetch, Mma, Split, Tail, Auto, Count };
            constexpr int rounds = 7;
            std::array<std::array<float, rounds>, Count> times{};
            std::array<int, Count> order{Blas, Prefetch, Mma, Split, Tail, Auto};
            for (int round = 0; round < rounds; ++round) {
                std::shuffle(order.begin(), order.end(), generator);
                for (int id : order) {
                    float& ms = times[id][round];
                    switch (id) {
                    case Blas: ms = time_bf16x3(blas, cols); break;
                    case Prefetch: ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_prefetch, cols); break;
                    case Mma: ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_mma, cols); break;
                    case Split: ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_split, cols); break;
                    case Tail: ms = time_bf16x3(cuda_op_lab::sgemm::launch_sgemm_advance_tail, cols); break;
                    case Auto: ms = time_bf16x3(automatic, cols); break;
                    }
                }
            }
            std::array<float, Count> median{};
            for (int id : order) {
                std::sort(times[id].begin(), times[id].end());
                median[id] = times[id][rounds / 2];
            }
            const auto [ref, pf, ma, sp, ta, chosen] = median;
            std::printf("%6d %10.5f %10.5f %10.5f %10.5f %10.5f %10s %10.5f %10.2f %10.2f\n",
                        cols, ref, pf, ma, sp, ta, choice, chosen, 100 * ref / chosen,
                        100 * std::min({pf, ma, sp, ta}) / chosen);
        }

        // release the resource ======================================================================================
        // release cuda event
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // release cublas handle
        cublasDestroy(handle);
        // sdandard cuda library design, create content -> use -> destory content

        // free cuda memory(while ptr will destory automatically with the function)
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);

        // if success, exit normally
        return max_rel_error < 5.0e-4f && naive_max_rel_error < 5.0e-4f 
            && shared_mem_max_rel_error < 5.0e-4f && reg_tile_max_rel_error <5.0e-4f
            && vec_reg_max_rel_error < 5.0e-4f && double_buf_max_rel_error < 5.0e-4f 
            && asynchronous_max_rel_error < 5.0e-4f && tile32_max_rel_error < 5.0e-4f
            && advance_max_rel_error < 5.0e-4f ? 0 : 1;
    }
    catch (const std::exception &error) // catch all the error under cpp std
    {
        // print error message
        std::fprintf(stderr, "error: %s\n", error.what());

        // clean resource
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (handle) cublasDestroy(handle);
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
        if (d_c) cudaFree(d_c);

        // exit abnormally
        return 1;
    }
}
