#include "common.h"
#include <cublas_v2.h>

#define CUBLAS_CHECK(x)                                                                 \
    do                                                                                  \
    {                                                                                   \
        cublasStatus_t _s = (x);                                                        \
        if (_s != CUBLAS_STATUS_SUCCESS)                                                \
        {                                                                               \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
            exit(1);                                                                    \
        }                                                                               \
    } while (0)

__global__ void softmax_rows_kernel(int N, double *S)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N)
        return;
    double max = -INFINITY;
    for (int i = 0; i < N; ++i)
    {
        if (max < S[row * N + i])
            max = S[row * N + i];
    }
    double sum = 0.0;
    for (int i = 0; i < N; ++i)
    {
        S[row * N + i] = exp(S[row * N + i] - max);
        sum = S[row * N + i] + sum;
    }
    for (int i = 0; i < N; ++i)
    {
        S[row * N + i] = S[row * N + i] / sum;
    }
}

int main(int argc, char **argv)
{
    AttnDims a = parseDims(argc, argv);
    int N = a.N, d = a.d;
    double scale = 1.0 / sqrt((double)d);

    double *hQ = makeQ(a), *hK = makeK(a), *hV = makeV(a);
    size_t qkvBytes = (size_t)N * d * sizeof(double);
    size_t sBytes = (size_t)N * N * sizeof(double);

    double *dQ, *dK, *dV, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dK, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dV, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dS, sBytes));
    CUDA_CHECK(cudaMalloc(&dO, qkvBytes));
    CUDA_CHECK(cudaMemset(dS, 0, sBytes));
    CUDA_CHECK(cudaMemset(dO, 0, qkvBytes));
    CUDA_CHECK(cudaMemcpy(dQ, hQ, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, qkvBytes, cudaMemcpyHostToDevice));

    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));

    // alpha/beta scalars for the two GEMMs (the QK^T GEMM uses scale):
    const double alpha_s = scale, beta0 = 0.0, alpha1 = 1.0;

    cudaEvent_t startE, stopE;
    cudaEventCreate(&startE);
    cudaEventCreate(&stopE);
    CUBLAS_CHECK(cublasDgemm(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, d,
        &alpha_s,
        dK, d,
        dQ, d,
        &beta0,
        dS, N));
    softmax_rows_kernel<<<(N + 255) / 256, 256>>>(N, dS);
    CUBLAS_CHECK(cublasDgemm(
        h,
        CUBLAS_OP_N, CUBLAS_OP_N,
        d, N, N,
        &alpha1,
        dV, d,
        dS, N,
        &beta0,
        dO, d));
    cudaDeviceSynchronize();
    cudaEventRecord(startE);

    CUBLAS_CHECK(cublasDgemm(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, d,
        &alpha_s,
        dK, d,
        dQ, d,
        &beta0,
        dS, N));
    softmax_rows_kernel<<<(N + 255) / 256, 256>>>(N, dS);
    CUBLAS_CHECK(cublasDgemm(
        h,
        CUBLAS_OP_N, CUBLAS_OP_N,
        d, N, N,
        &alpha1,
        dV, d,
        dS, N,
        &beta0,
        dO, d));

    cudaEventRecord(stopE);
    cudaEventSynchronize(stopE);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, startE, stopE);

    double *hO = (double *)malloc(qkvBytes);
    CUDA_CHECK(cudaMemcpy(hO, dO, qkvBytes, cudaMemcpyDeviceToHost));
    double cs = checksum(hO, (size_t)N * d);

    printf("%.3f,%.3f\n", cs, (double)ms);
    if ((size_t)N * d <= 4096)
        dumpOutput(hO, (size_t)N * d);
    printf("RESULT,program=c3_cublas,N=%d,d=%d,time_ms=%.3f,checksum=%.6f\n",
           N, d, (double)ms, cs);

    cublasDestroy(h);
    free(hQ);
    free(hK);
    free(hV);
    free(hO);
    cudaFree(dQ);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dS);
    cudaFree(dO);
    return 0;
}
