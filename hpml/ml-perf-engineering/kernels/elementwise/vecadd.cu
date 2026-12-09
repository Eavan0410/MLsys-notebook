// vector add, strided vs coalesced index mapping
#include "../common.cuh"

// each thread owns a contiguous chunk -> neighbouring threads are far apart in memory
__global__ void add_strided(const float *A, const float *B, float *C, int per_thread)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * per_thread;
    for (int j = 0; j < per_thread; ++j)
        C[start + j] = A[start + j] + B[start + j];
}

// grid-stride loop: at step j thread tid reads tid + j*T,
// so a warp reads 32 consecutive floats (one 128B transaction)
__global__ void add_coalesced(const float *A, const float *B, float *C, int per_thread)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int T = blockDim.x * gridDim.x;
    for (int j = 0; j < per_thread; ++j) {
        int idx = tid + j * T;
        C[idx] = A[idx] + B[idx];
    }
}

int main()
{
    const int grid = 240, block = 512;
    const int per_thread_list[] = {500, 1000, 2000};
    for (int per_thread : per_thread_list) {
        long n = (long)grid * block * per_thread;
        size_t bytes = n * sizeof(float);
        std::vector<float> hA(n), hB(n), hC(n);
        for (long i = 0; i < n; ++i) {
            hA[i] = (float)(i % 1000);
            hB[i] = 1.0f;
        }
        float *A, *B, *C;
        CUDA_CHECK(cudaMalloc(&A, bytes));
        CUDA_CHECK(cudaMalloc(&B, bytes));
        CUDA_CHECK(cudaMalloc(&C, bytes));
        CUDA_CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

        for (int v = 0; v < 2; ++v) {
            CUDA_CHECK(cudaMemset(C, 0, bytes));
            Stats s = time_ms([&] {
                if (v == 0) add_strided<<<grid, block>>>(A, B, C, per_thread);
                else add_coalesced<<<grid, block>>>(A, B, C, per_thread);
            });
            CUDA_CHECK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (long i = 0; i < n; ++i)
                if (hC[i] != hA[i] + hB[i]) { ok = false; break; }
            double gbps = 3.0 * bytes / (s.median / 1e3) / 1e9;
            printf("{\"bench\": \"vecadd\", \"variant\": \"%s\", \"n\": %ld, ", v == 0 ? "strided" : "coalesced", n);
            print_stats(s);
            printf(", \"gbps\": %.1f, \"correct\": %s}\n", gbps, ok ? "true" : "false");
        }
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
    }
    return 0;
}
