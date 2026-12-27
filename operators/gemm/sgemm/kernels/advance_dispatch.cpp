#include "../sgemm.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace cuda_op_lab::sgemm {
namespace {

struct Candidate {
    const char* name;
    decltype(&launch_sgemm_advance_mma) launch;
};
constexpr Candidate prefetch{"Prefetch", launch_sgemm_advance_prefetch};
constexpr Candidate mma{"MMA", launch_sgemm_advance_mma};
constexpr Candidate split{"Split", launch_sgemm_advance_split};
constexpr Candidate tail{"Tail", launch_sgemm_advance_tail};

struct Shape {
    int m, n, k;
    bool vecA, vecB, vecC;

    bool operator==(const Shape& s) const {
        return m == s.m && n == s.n && k == s.k &&
               vecA == s.vecA && vecB == s.vecB && vecC == s.vecC;
    }

    bool hasTailKernel() const {
        return n % 64 && m % 64 == 0 && k > 0 && k % 16 == 0 && vecA;
    }
};

Shape shapeOf(const float* a, const float* b, const float* c, int m, int n, int k) {
    return {m, n, k, reinterpret_cast<uintptr_t>(a) % alignof(float4) == 0,
            reinterpret_cast<uintptr_t>(b) % alignof(float4) == 0,
            reinterpret_cast<uintptr_t>(c) % alignof(float2) == 0};
}

// One host thread can tune a small working set without locking the launch
// path. Store only launcher identities, never pointers to matrices or streams.
struct DispatchState {
    struct Entry { Shape shape; const Candidate* choice; };
    std::array<Entry, 64> entries{};
    int device = -1, sms = 0;
    unsigned count = 0, next = 0;

    cudaError_t refreshDevice() {
        int current;
        cudaError_t status = cudaGetDevice(&current);
        if (status != cudaSuccess || current == device) return status;
        status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, current);
        if (status != cudaSuccess) return status;
        device = current;
        count = next = 0;
        return cudaSuccess;
    }

    Entry* find(Shape s) {
        for (unsigned i = 0; i < count; ++i)
            if (entries[i].shape == s) return &entries[i];
        return nullptr;
    }

    void remember(Shape s, const Candidate* choice) {
        if (auto* entry = find(s)) {
            entry->choice = choice;
        } else {
            entries[next] = {s, choice};
            next = (next + 1) % entries.size();
            if (count < entries.size()) ++count;
        }
    }
};
thread_local DispatchState state;

const Candidate& predict(Shape s, int sms) {
    if (s.k == 0 || sms <= 0) return mma;
    const int64_t tiles = ((s.m + 63LL) / 64) * ((s.n + 63LL) / 64);
    const int64_t blocksPerSM = (tiles + sms - 1) / sms;
    const int width = s.n % 64;
    // Split doubles M per CTA and the warp count per CTA. With an odd
    // maximum CTA count per SM it adds a half-empty pair on the last wave.
    const bool balanced = blocksPerSM % 2 == 0 && s.m % 128 == 0;
    if (s.hasTailKernel()) {
        // With two CTAs per SM a long reduction can amortize splitting B
        // over twice as many rows, provided there are enough full N tiles.
        if (balanced && blocksPerSM == 2 && s.n >= 256 && s.k >= 1536) return split;
        // A wide edge still costs 64 columns of MMA. Only switch away
        // from Tail for long reductions in the fourth group of blocks.
        // A nearly full group can favor the larger CTA on odd strides.
        if (width > 48 && blocksPerSM == 4 && s.k >= 1024) {
            if (balanced && tiles * 2 > 7LL * sms && s.n % 4) return split;
            return prefetch;
        }
        return tail;
    }

    const bool aligned = !width && s.k % 16 == 0 && s.vecA && s.vecB && s.vecC;
    if (aligned) {
        // For very short reductions Split's larger CTA rarely pays off.
        if (balanced && s.k >= (blocksPerSM <= 4 ? 128 : 256)) return split;
        return mma;
    }
    // Mixed tails run the guarded loops. In this case Tail aliases MMA.
    if (s.k >= 1024 && blocksPerSM % 2 == 0 && (s.k % 16 || (s.m % 64 && width))) {
        if (width && balanced && blocksPerSM == 2) return split;
        return prefetch;
    }
    return mma;
}

struct Timer {
    cudaEvent_t begin{}, end{};
    ~Timer() {
        if (end) cudaEventDestroy(end);
        if (begin) cudaEventDestroy(begin);
    }

    cudaError_t measure(const Candidate& candidate, const float* a, const float* b, float* c,
                        Shape s, cudaStream_t stream, int repeats, float& ms) {
        auto status = cudaEventRecord(begin, stream);
        if (status != cudaSuccess) return status;
        for (int i = 0; i < repeats; ++i)
            candidate.launch(a, b, c, s.m, s.n, s.k, stream);
        status = cudaPeekAtLastError();
        if (status == cudaSuccess) status = cudaEventRecord(end, stream);
        if (status == cudaSuccess) status = cudaEventSynchronize(end);
        if (status == cudaSuccess) status = cudaEventElapsedTime(&ms, begin, end);
        return status;
    }
};

}  // namespace

const char* launch_sgemm_advance_auto(const float* a, const float* b, float* c,
                                      int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0) return "None";
    const Shape s = shapeOf(a, b, c, m, n, k);
    const Candidate* chosen = &mma;
    if (state.refreshDevice() == cudaSuccess) {
        const auto* entry = state.find(s);
        chosen = entry ? entry->choice : &predict(s, state.sms);
    }
    chosen->launch(a, b, c, m, n, k, stream);
    return chosen->name;
}

cudaError_t tune_sgemm_advance_auto(const float* a, const float* b, float* c,
                                   int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k == 0) return cudaSuccess;
    cudaStreamCaptureStatus capture;
    auto status = cudaStreamIsCapturing(stream, &capture);
    if (status != cudaSuccess) return status;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    status = state.refreshDevice();
    if (status != cudaSuccess) return status;
    const Shape s = shapeOf(a, b, c, m, n, k);
    Timer timer;
    status = cudaEventCreate(&timer.begin);
    if (status == cudaSuccess) status = cudaEventCreate(&timer.end);
    if (status != cudaSuccess) return status;

    const Candidate* candidates[] = {&mma, &prefetch, &split, &tail};
    const int count = s.hasTailKernel() ? 4 : 3;  // Otherwise Tail launches MMA.
    constexpr int rounds = 5;
    std::array<float, rounds> times[4];
    float warmup;
    for (int i = 0; i < count; ++i) {
        status = timer.measure(*candidates[i], a, b, c, s, stream, 1, warmup);
        if (status != cudaSuccess) return status;
    }
    const int repeats = std::clamp(static_cast<int>(0.2f / std::max(warmup, 0.001f)), 1, 32);
    for (int r = 0; r < rounds; ++r) {
        for (int j = 0; j < count; ++j) {
            const int i = (j + r) % count;
            status = timer.measure(*candidates[i], a, b, c, s, stream, repeats, times[i][r]);
            if (status != cudaSuccess) return status;
        }
    }
    int best = 0;
    for (int i = 0; i < count; ++i) {
        std::sort(times[i].begin(), times[i].end());
        if (times[i][rounds / 2] < times[best][rounds / 2]) best = i;
    }
    state.remember(s, candidates[best]);
    return cudaSuccess;
}

}  // namespace cuda_op_lab::sgemm
