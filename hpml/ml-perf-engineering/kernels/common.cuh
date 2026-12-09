// small helpers shared by the kernel benchmarks
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(x)                                                                         \
    do {                                                                                      \
        cudaError_t err_ = (x);                                                               \
        if (err_ != cudaSuccess) {                                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
                    __LINE__);                                                                \
            exit(1);                                                                          \
        }                                                                                     \
    } while (0)

struct Stats {
    float median, p10, p90;
    int n;
};

// time fn() with CUDA events: `warmup` untimed runs, then `reps` timed runs
template <class F>
Stats time_ms(F fn, int warmup = 3, int reps = 20)
{
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    std::vector<float> t(reps);
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(start);
        fn();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&t[i], start, stop);
    }
    CUDA_CHECK(cudaGetLastError());
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(t.begin(), t.end());
    return {t[reps / 2], t[(int)(0.1 * (reps - 1))], t[(int)(0.9 * (reps - 1) + 0.5)], reps};
}

// one timed run with nothing before it (to see first-call costs)
template <class F>
float time_once_ms(F fn)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    fn();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

// results are printed as one JSON object per line
inline void print_stats(const Stats &s)
{
    printf("\"median_ms\": %.4f, \"p10_ms\": %.4f, \"p90_ms\": %.4f, \"reps\": %d", s.median, s.p10, s.p90, s.n);
}
