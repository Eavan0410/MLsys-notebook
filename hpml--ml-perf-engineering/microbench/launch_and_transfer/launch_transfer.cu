// vector add of n floats launched three ways, with explicit copies or with unified memory.
// 1: one kernel per element  2: one 256-thread kernel per 256 elements  3: one launch for everything
#include "../../kernels/common.cuh"

__global__ void add(long n, long offset, float *z, const float *x, const float *y)
{
    long i = offset + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = x[i] + y[i];
}

void launch(int scenario, long n, float *z, const float *x, const float *y)
{
    if (scenario == 1)
        for (long m = 0; m < n; ++m) add<<<1, 1>>>(n, m, z, x, y);
    else if (scenario == 2)
        for (long m = 0; m < n; m += 256) add<<<1, 256>>>(n, m, z, x, y);
    else
        add<<<(n + 255) / 256, 256>>>(n, 0, z, x, y);
}

bool check(const float *z, long n)
{
    for (long i = 0; i < n; ++i)
        if (z[i] != 3.0f) return false;
    return true;
}

int main()
{
    const int Ks[] = {1, 5, 10, 50, 100};  // millions of elements
    for (int K : Ks) {
        long n = K * 1000000L;
        size_t bytes = n * sizeof(float);
        for (int scenario = 1; scenario <= 3; ++scenario) {
            if (scenario == 1 && K > 10) continue;  // far too slow

            // explicit: copy first, time only the kernels
            std::vector<float> hx(n, 1.0f), hy(n, 2.0f), hz(n);
            float *x, *y, *z;
            CUDA_CHECK(cudaMalloc(&x, bytes));
            CUDA_CHECK(cudaMalloc(&y, bytes));
            CUDA_CHECK(cudaMalloc(&z, bytes));
            CUDA_CHECK(cudaMemcpy(x, hx.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(y, hy.data(), bytes, cudaMemcpyHostToDevice));
            float ms;
            if (scenario == 3) ms = time_ms([&] { launch(3, n, z, x, y); }).median;
            else ms = time_once_ms([&] { launch(scenario, n, z, x, y); });
            CUDA_CHECK(cudaMemcpy(hz.data(), z, bytes, cudaMemcpyDeviceToHost));
            printf("{\"bench\": \"launch\", \"memory\": \"explicit\", \"scenario\": %d, \"K\": %d, \"ms\": %.3f, \"correct\": %s}\n",
                   scenario, K, ms, check(hz.data(), n) ? "true" : "false");
            cudaFree(x);
            cudaFree(y);
            cudaFree(z);

            // unified memory: pages move to the GPU on first touch, inside the timed region
            float *ux, *uy, *uz;
            CUDA_CHECK(cudaMallocManaged(&ux, bytes));
            CUDA_CHECK(cudaMallocManaged(&uy, bytes));
            CUDA_CHECK(cudaMallocManaged(&uz, bytes));
            for (long i = 0; i < n; ++i) {
                ux[i] = 1.0f;
                uy[i] = 2.0f;
            }
            ms = time_once_ms([&] { launch(scenario, n, uz, ux, uy); });
            CUDA_CHECK(cudaDeviceSynchronize());
            printf("{\"bench\": \"launch\", \"memory\": \"managed\", \"scenario\": %d, \"K\": %d, \"ms\": %.3f, \"correct\": %s}\n",
                   scenario, K, ms, check(uz, n) ? "true" : "false");
            cudaFree(ux);
            cudaFree(uy);
            cudaFree(uz);
        }
    }
    return 0;
}
