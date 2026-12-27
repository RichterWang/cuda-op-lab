#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "benchmark/attention_reference.h"

#define CUDA_CHECK(expr)                                                                                          \
    do                                                                                                            \
    {                                                                                                             \
        const cudaError_t status = (expr);                                                                        \
        if (status != cudaSuccess)                                                                                \
        {                                                                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(status), __FILE__, __LINE__);     \
            std::exit(EXIT_FAILURE);                                                                              \
        }                                                                                                         \
    } while (0)

namespace cuda_op_lab::flash_attention
{
#define DECL(n)                                                                                                   \
    void launch_attention_fusedtiling_##n(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,       \
                                          __nv_bfloat16*, const AttentionShape&, bool, cudaStream_t)
DECL(b01);
DECL(b10);
DECL(c1_sync);
DECL(c1_async);
DECL(v2b_single);
#undef DECL
} // namespace cuda_op_lab::flash_attention
using namespace cuda_op_lab::flash_attention;
using namespace cuda_op_lab::flash_attention::benchmark;
using Launcher = void (*)(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
                          const AttentionShape&, bool, cudaStream_t);
struct Variant
{
    const char* name;
    Launcher call;
    bool v0;
};
const Variant variants[] = {{"v0", nullptr, true},
                            {"v2a", launch_attention_fusedtiling, false},
                            {"v2b", launch_attention_fusedtiling_v2b, false},
                            {"b01", launch_attention_fusedtiling_b01, false},
                            {"b10", launch_attention_fusedtiling_b10, false},
                            {"c1_sync", launch_attention_fusedtiling_c1_sync, false},
                            {"c1_async", launch_attention_fusedtiling_c1_async, false},
                            {"v2b_single", launch_attention_fusedtiling_v2b_single, false}};
void launch(const Variant& x, Buffers& b)
{
    if (x.v0)
        launch_attention_unfused(b.q, b.k, b.v, b.o, b.workspace, b.shape, b.causal, nullptr);
    else
        x.call(b.q, b.k, b.v, b.o, b.shape, b.causal, nullptr);
    CUDA_CHECK(cudaGetLastError());
}
int main(int argc, char** argv)
{
    constexpr int variant_count = std::size(variants);
    if (argc == 8 && std::string(argv[1]) == "--profile")
    {
        int id = -1;
        for (int i = 0; i < variant_count; i++)
            if (std::string(argv[2]) == variants[i].name)
                id = i;
        if (id <= 0)
            return 2;
        AttentionShape sh{std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6])};
        if (sh.batch <= 0 || sh.heads <= 0 || sh.seq_len <= 0 || (sh.head_dim != 64 && sh.head_dim != 128))
            return 2;
        bool causal = std::atoi(argv[7]);
        size_t count = (size_t)sh.batch * sh.heads * sh.seq_len * sh.head_dim,
               bytes = count * sizeof(__nv_bfloat16);
        std::vector<__nv_bfloat16> x(count);
        __nv_bfloat16 *q, *k, *v, *o;
        CUDA_CHECK(cudaMalloc(&q, bytes));
        CUDA_CHECK(cudaMalloc(&k, bytes));
        CUDA_CHECK(cudaMalloc(&v, bytes));
        CUDA_CHECK(cudaMalloc(&o, bytes));
        for (auto p : std::array<std::pair<__nv_bfloat16*, int>, 3>{{{q, 11}, {k, 22}, {v, 33}}})
        {
            fill_normal(x, p.second);
            CUDA_CHECK(cudaMemcpy(p.first, x.data(), bytes, cudaMemcpyHostToDevice));
        }
        Buffers buf{q, k, v, o, nullptr, sh, causal};
        for (int i = 0; i < 6; i++)
            launch(variants[id], buf);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(q);
        cudaFree(k);
        cudaFree(v);
        cudaFree(o);
        return 0;
    }
    const int samples = argc > 1 ? std::atoi(argv[1]) : 30;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 1;
    if (samples < 1 || repeats < 1)
        return 2;
    const std::filesystem::path root = "results/raw/flash_attention/ablation";
    std::filesystem::create_directories(root);
    std::ofstream correct(root / "correctness.csv");
    correct.exceptions(std::ios::failbit | std::ios::badbit);
    correct << "variant,d,n,causal,input,max_abs,max_row_ulp,nonfinite,status\n";
    bool pass[variant_count];
    std::fill(std::begin(pass), std::end(pass), true);
    for (int d : {64, 128})
        for (int n : {1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256})
            for (bool causal : {false, true})
                for (int input = 0; input < 5; input++)
                {
                    AttentionShape s{1, 2, n, d};
                    size_t count = (size_t)2 * n * d, bytes = count * sizeof(__nv_bfloat16);
                    std::vector<__nv_bfloat16> q(count), k(count), v(count), o(count);
                    std::vector<double> ref(count);
                    fill_normal(q, 11);
                    fill_normal(k, 22);
                    fill_normal(v, 33);
                    if (input == 1)
                        for (size_t i = 0; i < count; i++)
                            q[i] = k[i] = v[i] = __float2bfloat16(0);
                    if (input == 2)
                        for (size_t i = 0; i < count; i++)
                            q[i] = k[i] = v[i] = __float2bfloat16(1);
                    if (input == 3)
                        for (size_t i = 0; i < count; i++)
                            v[i] = __float2bfloat16((int)(i % d) - d / 2);
                    if (input == 4)
                        for (size_t i = 0; i < count; i++)
                        {
                            q[i] = __float2bfloat16(__bfloat162float(q[i]) * 4);
                            k[i] = __float2bfloat16(__bfloat162float(k[i]) * 4);
                        }
                    reference_attention(q, k, v, ref, s, causal);
                    __nv_bfloat16 *dq, *dk, *dv, *out;
                    float* ws;
                    CUDA_CHECK(cudaMalloc(&dq, bytes));
                    CUDA_CHECK(cudaMalloc(&dk, bytes));
                    CUDA_CHECK(cudaMalloc(&dv, bytes));
                    CUDA_CHECK(cudaMalloc(&out, bytes));
                    CUDA_CHECK(cudaMalloc(&ws, unfused_workspace_bytes(s)));
                    CUDA_CHECK(cudaMemcpy(dq, q.data(), bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dk, k.data(), bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dv, v.data(), bytes, cudaMemcpyHostToDevice));
                    Buffers buf{dq, dk, dv, out, ws, s, causal};
                    for (int z = 0; z < variant_count; z++)
                    {
                        CUDA_CHECK(cudaMemset(out, 0xff, bytes));
                        launch(variants[z], buf);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        CUDA_CHECK(cudaMemcpy(o.data(), out, bytes, cudaMemcpyDeviceToHost));
                        const auto accuracy = compare(o, ref, s);
                        const auto bad = accuracy.output_nan + accuracy.output_inf + accuracy.reference_nan +
                                         accuracy.reference_inf;
                        const bool ok = accuracy.passed();
                        pass[z] &= ok;
                        correct << variants[z].name << ',' << d << ',' << n << ',' << causal << ',' << input << ','
                                << accuracy.max_abs << ',' << accuracy.ulp << ',' << bad << ','
                                << (ok ? "PASS" : "FAIL") << '\n';
                    }
                    cudaFree(dq);
                    cudaFree(dk);
                    cudaFree(dv);
                    cudaFree(out);
                    cudaFree(ws);
                }
    correct.close();
    for (int z = 0; z < variant_count; z++)
        std::printf("%s correctness %s\n", variants[z].name, pass[z] ? "PASS" : "FAIL");
    struct Case2
    {
        int b, h, n, d;
        bool c;
    };
    std::vector<Case2> cases = {Case2{4, 8, 512, 64, false}, Case2{2, 8, 2048, 64, false},
                                Case2{1, 8, 2048, 128, true}};
    for (int group = 0; group < 4; group++)
    {
        const char* directories[] = {"a_overall", "b_v_access", "c_v2a_pipeline", "d_v2b_pipeline"};
        const auto directory = root / directories[group];
        std::filesystem::create_directories(directory);
        std::ofstream csv(directory / "raw.csv");
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv << "sample_id,order,variant,batch,heads,seq_len,head_dim,causal,seed,calls_per_sample,latency_ms,"
               "correctness_status,workspace_bytes\n";
        std::vector<int> ids = group == 0   ? std::vector<int>{0, 1, 2}
                               : group == 1 ? std::vector<int>{1, 3, 4, 2}
                               : group == 2 ? std::vector<int>{5, 6, 1}
                                            : std::vector<int>{2, 7};
        auto group_cases = cases;
        if (group == 3)
        {
            group_cases = {{4, 8, 512, 64, false},   {4, 8, 512, 64, true},   {2, 8, 2048, 64, false},
                           {2, 8, 2048, 64, true},   {4, 8, 512, 128, false}, {4, 8, 512, 128, true},
                           {1, 8, 2048, 128, false}, {1, 8, 2048, 128, true}};
        }
        if (group == 0)
        {
            group_cases.push_back({4, 8, 512, 64, true});
            group_cases.push_back({2, 8, 2048, 64, true});
            group_cases.push_back({1, 8, 4096, 64, true});
        }
        for (auto c : group_cases)
        {
            AttentionShape s{c.b, c.h, c.n, c.d};
            size_t count = (size_t)c.b * c.h * c.n * c.d, bytes = count * sizeof(__nv_bfloat16);
            std::vector<__nv_bfloat16> x(count);
            __nv_bfloat16 *q, *k, *v, *o;
            float* ws;
            CUDA_CHECK(cudaMalloc(&q, bytes));
            CUDA_CHECK(cudaMalloc(&k, bytes));
            CUDA_CHECK(cudaMalloc(&v, bytes));
            CUDA_CHECK(cudaMalloc(&o, bytes));
            CUDA_CHECK(cudaMalloc(&ws, unfused_workspace_bytes(s)));
            for (auto p : std::array<std::pair<__nv_bfloat16*, int>, 3>{{{q, 11}, {k, 22}, {v, 33}}})
            {
                fill_normal(x, p.second);
                CUDA_CHECK(cudaMemcpy(p.first, x.data(), bytes, cudaMemcpyHostToDevice));
            }
            Buffers buf{q, k, v, o, ws, s, c.c};
            for (int id : ids)
                if (pass[id])
                    for (int i = 0; i < 10; i++)
                        launch(variants[id], buf);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
            for (int sample = 0; sample < samples; sample++)
                for (int idx = 0; idx < (int)ids.size(); idx++)
                {
                    int id = ids[(idx + sample) % ids.size()];
                    if (!pass[id])
                        continue;
                    CUDA_CHECK(cudaEventRecord(start));
                    for (int j = 0; j < repeats; j++)
                        launch(variants[id], buf);
                    CUDA_CHECK(cudaEventRecord(stop));
                    CUDA_CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                    csv << sample << ',' << idx << ',' << variants[id].name << ',' << c.b << ',' << c.h << ','
                        << c.n << ',' << c.d << ',' << c.c << ",11/22/33," << repeats << ',' << ms / repeats
                        << ",PASS," << (variants[id].v0 ? unfused_workspace_bytes(s) : 0) << '\n';
                }
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            cudaFree(q);
            cudaFree(k);
            cudaFree(v);
            cudaFree(o);
            cudaFree(ws);
            std::printf("group %c N=%d D=%d done\n", 'A' + group, c.n, c.d);
            fflush(stdout);
        }
    }
    return std::all_of(std::begin(pass), std::end(pass), [](bool x) { return x; }) ? 0 : 1;
}
