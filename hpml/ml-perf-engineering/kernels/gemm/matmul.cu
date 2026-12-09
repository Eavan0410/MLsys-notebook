// fp32 matmul C = A * B (row-major, n x n): shared-memory tiling, register blocking, cuBLAS
#include "../common.cuh"
#include <cmath>
#include <cublas_v2.h>

#define BLOCK 16      // threads per block side
#define FOOTPRINT 32  // tile of C per block in the register-blocked kernel

// baseline: one output per thread, 16x16 tiles in shared memory
__global__ void mm_tiled(const float *A, const float *B, float *C, int n)
{
    __shared__ float As[BLOCK][BLOCK];
    __shared__ float Bs[BLOCK][BLOCK];
    int row = blockIdx.y * BLOCK + threadIdx.y;
    int col = blockIdx.x * BLOCK + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < n; t += BLOCK) {
        As[threadIdx.y][threadIdx.x] = A[row * n + t + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * n + col];
        __syncthreads();
#pragma unroll
        for (int e = 0; e < BLOCK; ++e)
            acc += As[threadIdx.y][e] * Bs[e][threadIdx.x];
        __syncthreads();
    }
    C[row * n + col] = acc;
}

// 16x16 threads compute a 32x32 tile of C, 4 outputs per thread.
// thread (r, c) owns (r, c), (r, c+16), (r+16, c), (r+16, c+16) so warp accesses stay coalesced.
// rows of As/Bs are padded by BLOCK to avoid bank conflicts
__global__ void mm_regblock(const float *A, const float *B, float *C, int n)
{
    __shared__ float As[FOOTPRINT][FOOTPRINT + BLOCK];
    __shared__ float Bs[FOOTPRINT][FOOTPRINT + BLOCK];
    int r = threadIdx.y, c = threadIdx.x;
    int row0 = blockIdx.y * FOOTPRINT, col0 = blockIdx.x * FOOTPRINT;
    float c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f;

    for (int t = 0; t < n; t += FOOTPRINT) {
        As[r][c] = A[(row0 + r) * n + t + c];
        As[r][c + BLOCK] = A[(row0 + r) * n + t + c + BLOCK];
        As[r + BLOCK][c] = A[(row0 + r + BLOCK) * n + t + c];
        As[r + BLOCK][c + BLOCK] = A[(row0 + r + BLOCK) * n + t + c + BLOCK];
        Bs[r][c] = B[(t + r) * n + col0 + c];
        Bs[r][c + BLOCK] = B[(t + r) * n + col0 + c + BLOCK];
        Bs[r + BLOCK][c] = B[(t + r + BLOCK) * n + col0 + c];
        Bs[r + BLOCK][c + BLOCK] = B[(t + r + BLOCK) * n + col0 + c + BLOCK];
        __syncthreads();
#pragma unroll
        for (int e = 0; e < FOOTPRINT; ++e) {
            c1 += As[r][e] * Bs[e][c];
            c2 += As[r][e] * Bs[e][c + BLOCK];
            c3 += As[r + BLOCK][e] * Bs[e][c];
            c4 += As[r + BLOCK][e] * Bs[e][c + BLOCK];
        }
        __syncthreads();
    }
    C[(row0 + r) * n + col0 + c] = c1;
    C[(row0 + r) * n + col0 + c + BLOCK] = c2;
    C[(row0 + r + BLOCK) * n + col0 + c] = c3;
    C[(row0 + r + BLOCK) * n + col0 + c + BLOCK] = c4;
}

int main()
{
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);  // plain fp32, no TF32

    const int sizes[] = {256, 512, 1024, 2048, 4096};
    for (int n : sizes) {
        size_t bytes = (size_t)n * n * sizeof(float);
        std::vector<float> hA((size_t)n * n), hB((size_t)n * n), hRef((size_t)n * n), hC((size_t)n * n);
        srand(0);
        for (size_t i = 0; i < hA.size(); ++i) {
            hA[i] = rand() / (float)RAND_MAX - 0.5f;
            hB[i] = rand() / (float)RAND_MAX - 0.5f;
        }
        float *A, *B, *C, *Ref;
        CUDA_CHECK(cudaMalloc(&A, bytes));
        CUDA_CHECK(cudaMalloc(&B, bytes));
        CUDA_CHECK(cudaMalloc(&C, bytes));
        CUDA_CHECK(cudaMalloc(&Ref, bytes));
        CUDA_CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

        // row-major C = A B is column-major C^T = B^T A^T, so swap the operands
        const float one = 1.0f, zero = 0.0f;
        auto run_cublas = [&](float *out) {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, out, n);
        };
        run_cublas(Ref);
        CUDA_CHECK(cudaMemcpy(hRef.data(), Ref, bytes, cudaMemcpyDeviceToHost));

        const char *names[] = {"tiled", "regblock", "cublas"};
        for (int v = 0; v < 3; ++v) {
            CUDA_CHECK(cudaMemset(C, 0, bytes));
            Stats s = time_ms([&] {
                if (v == 0) mm_tiled<<<dim3(n / BLOCK, n / BLOCK), dim3(BLOCK, BLOCK)>>>(A, B, C, n);
                else if (v == 1) mm_regblock<<<dim3(n / FOOTPRINT, n / FOOTPRINT), dim3(BLOCK, BLOCK)>>>(A, B, C, n);
                else run_cublas(C);
            });
            CUDA_CHECK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
            double max_err = 0.0;
            for (size_t i = 0; i < hC.size(); ++i)
                max_err = fmax(max_err, fabs((double)hC[i] - hRef[i]));
            double tflops = 2.0 * n * n * (double)n / (s.median / 1e3) / 1e12;
            printf("{\"bench\": \"matmul\", \"variant\": \"%s\", \"n\": %d, ", names[v], n);
            print_stats(s);
            printf(", \"tflops\": %.3f, \"max_abs_err_vs_cublas\": %.2e}\n", tflops, max_err);
        }
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
        cudaFree(Ref);
    }
    cublasDestroy(handle);
    return 0;
}
