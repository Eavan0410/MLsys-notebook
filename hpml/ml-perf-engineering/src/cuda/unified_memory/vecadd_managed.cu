#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "timer.h"

__global__ void addKernel(long n, int offset, float *z, const float *x, const float *y)
{
    long i = (long)offset + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        z[i] = x[i] + y[i];
}

static float runScenario(int scenario, long n, float *z, const float *x, const float *y)
{
    GpuTimer timer;
    timer.start();
    if (scenario == 1)
    {
        for (long m = 0; m < n; ++m)
        {
            addKernel<<<1, 1>>>(n, m, z, x, y);
        }
    }
    else if (scenario == 2)
    {
        for (long m = 0; m < n; m += 256)
        {
            addKernel<<<1, 256>>>(n, m, z, x, y);
        }
    }
    else
    {
        addKernel<<<(n + 255) / 256, 256>>>(n, 0, z, x, y);
    }
    timer.stop();
    return timer.elapsed_ms();
}

int main(int argc, char **argv)
{
    // optional args: list of K values
    std::vector<int> Ks;
    if (argc > 1)
    {
        for (int i = 1; i < argc; ++i)
            Ks.push_back(atoi(argv[i]));
    }
    else
    {
        Ks = {1, 5, 10, 50, 100};
    }
    for (size_t kidx = 0; kidx < Ks.size(); ++kidx)
    {
        int K = Ks[kidx];
        long n = (long)K * 1000000L;
        size_t bytes = (size_t)n * sizeof(float);

        for (int scenario = 1; scenario <= 3; ++scenario)
        {
            // scenario 1 is too slow for large K
            if (scenario == 1 && K > 10)
                continue;
            float *x, *y, *z;
            cudaMallocManaged(&x, bytes);
            cudaMallocManaged(&y, bytes);
            cudaMallocManaged(&z, bytes);
            for (long i = 0; i < n; ++i)
            {
                x[i] = 1.0f;
                y[i] = 2.0f;
            }

            float ms = runScenario(scenario, n, z, x, y);
            cudaDeviceSynchronize(); // wait before reading z on the host

            double checksum = 0.0;
            for (long i = 0; i < n; ++i)
                checksum += z[i];
            bool correct = (checksum == 3.0 * (double)n);

            printf("K=%d scenario=%d time_ms=%.3f checksum=%.1f %s\n",
                   K, scenario, ms, checksum, correct ? "PASSED" : "FAILED");
            printf("RESULT,program=q3_unified,scenario=%d,K=%d,n=%ld,time_ms=%.3f,checksum=%.1f,correct=%d\n",
                   scenario, K, n, ms, checksum, correct ? 1 : 0);

            cudaFree(x);
            cudaFree(y);
            cudaFree(z);
        }
    }
    return 0;
}
