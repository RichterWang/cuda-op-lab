#pragma once

#include "flash_attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace cuda_op_lab::flash_attention::benchmark
{

constexpr float kUlpTolerance = 2.0f;
constexpr double kRowScaleFloor = 1.0e-6;

inline void fill_normal(std::vector<__nv_bfloat16>& host, unsigned seed)
{
    std::mt19937 engine(seed);
    // true distribution of the training value
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& value : host)
        value = __float2bfloat16(dist(engine));
}

// Smallest BF16 subnormal is 2^-133.
inline float bf16_ulp(float value)
{
    if (value == 0.0f || !std::isfinite(value))
        return std::ldexp(1.0f, -126 - 7);

    int exponent = 0;
    std::frexp(std::abs(value), &exponent); // get exponent
    return std::ldexp(1.0f, std::max(exponent - 8, -133));
}

// baseline reference kernel
inline void reference_attention(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                                const std::vector<__nv_bfloat16>& v, std::vector<double>& out,
                                const AttentionShape& shape, bool causal)
{
    const int n = shape.seq_len;
    const int d = shape.head_dim;
    const double scale = static_cast<double>(default_scale(d));

    std::vector<double> scores(static_cast<size_t>(n));

    for (int bh = 0; bh < shape.batch * shape.heads; ++bh)
    {
        const size_t slab = static_cast<size_t>(bh) * n * d;

        for (int query = 0; query < n; ++query)
        {
            const int limit = causal ? query + 1 : n;

            double row_max = -1.0e300;
            for (int key = 0; key < limit; ++key)
            {
                double dot = 0.0;
                for (int dim = 0; dim < d; ++dim)
                    dot += static_cast<double>(__bfloat162float(q[slab + static_cast<size_t>(query) * d + dim])) *
                           static_cast<double>(__bfloat162float(k[slab + static_cast<size_t>(key) * d + dim]));
                scores[key] = dot * scale;
                row_max = std::max(row_max, scores[key]);
            }

            double sum = 0.0;
            for (int key = 0; key < limit; ++key)
            {
                scores[key] = std::exp(scores[key] - row_max);
                sum += scores[key];
            }

            for (int dim = 0; dim < d; ++dim)
            {
                double accumulator = 0.0;
                for (int key = 0; key < limit; ++key)
                    accumulator +=
                        scores[key] *
                        static_cast<double>(__bfloat162float(v[slab + static_cast<size_t>(key) * d + dim]));
                out[slab + static_cast<size_t>(query) * d + dim] = accumulator / sum;
            }
        }
    }
}

struct Accuracy
{
    double vs_double = 0.0;
    double row_scaled = 0.0;
    double max_abs = 0.0;
    double ulp = 0.0;
    size_t output_nan = 0;
    size_t output_inf = 0;
    size_t reference_nan = 0;
    size_t reference_inf = 0;

    bool passed() const
    {
        return output_nan == 0 && output_inf == 0 && reference_nan == 0 && reference_inf == 0 &&
               std::isfinite(ulp) && ulp <= kUlpTolerance;
    }
};

// Use the largest reference magnitude in each row to handle cancellation.
inline Accuracy compare(const std::vector<__nv_bfloat16>& device_out, const std::vector<double>& reference,
                        const AttentionShape& shape)
{
    Accuracy result;

    const int rows = shape.batch * shape.heads * shape.seq_len;
    const int d = shape.head_dim;

    for (int row = 0; row < rows; ++row)
    {
        const size_t base = static_cast<size_t>(row) * d;

        double row_scale = 0.0;
        for (int dim = 0; dim < d; ++dim)
            if (std::isfinite(reference[base + dim]))
                row_scale = std::max(row_scale, std::abs(reference[base + dim]));

        const float scale_ulp = bf16_ulp(static_cast<float>(row_scale)); // reference of ulp

        for (int dim = 0; dim < d; ++dim)
        {
            const float got = __bfloat162float(device_out[base + dim]);
            const double want = reference[base + dim];

            // Check before std::max: a NaN difference can otherwise disappear.
            result.output_nan += std::isnan(got);
            result.output_inf += std::isinf(got);
            result.reference_nan += std::isnan(want);
            result.reference_inf += std::isinf(want);
            if (!std::isfinite(got) || !std::isfinite(want))
            {
                result.vs_double = result.row_scaled = result.max_abs = result.ulp =
                    std::numeric_limits<double>::infinity();
                continue;
            }

            const double abs_error = std::abs(static_cast<double>(got) - want);
            const double denominator = std::max(std::abs(want), 1.0e-6);
            result.vs_double = std::max(result.vs_double, abs_error / denominator);
            result.max_abs = std::max(result.max_abs, abs_error);
            // max_{row,dim} |O - O_ref| / max(max_dim |O_ref|, epsilon).
            // This is independent of BF16 rounding and the ULP metric below.
            result.row_scaled = std::max(result.row_scaled, abs_error / std::max(row_scale, kRowScaleFloor));

            const float rounded = __bfloat162float(__float2bfloat16(static_cast<float>(want)));
            result.ulp = std::max(result.ulp, std::abs(static_cast<double>(got) - rounded) / scale_ulp);
        }
    }

    return result;
}

struct Buffers
{
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    __nv_bfloat16* o;
    float* workspace;
    AttentionShape shape;
    bool causal;
};

} // namespace cuda_op_lab::flash_attention::benchmark
