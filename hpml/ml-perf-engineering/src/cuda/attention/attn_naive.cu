#include "common.h"

// S = scale * Q K^T, one thread per element
__global__ void scores_kernel(int N, int d, double scale,
                              const double *Q, const double *K, double *S)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= N || row >= N)
        return;
    double sum = 0.0;
    for (int t = 0; t < d; ++t)
    {
        sum += Q[row * d + t] * K[col * d + t];
    }
    S[row * N + col] = scale * sum;
}

// safe softmax, one thread per row
__global__ void softmax_rows_kernel(int N, double *S)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N)
        return;
    double max = -INFINITY;
    for (int i = 0; i < N; ++i)
    {
        if (max < S[row * N + i])
        {
            max = S[row * N + i];
        }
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

// O = P V, one thread per element
__global__ void output_kernel(int N, int d, const double *P, const double *V, double *O)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= d || row >= N)
        return;
    double sum = 0.0;
    for (int t = 0; t < N; ++t)
    {
        sum += P[row * N + t] * V[t * d + col];
    }
    O[row * d + col] = sum;
}

int main(int argc, char **argv)
{
    AttnDims a = parseDims(argc, argv);
    double scale = 1.0 / sqrt((double)a.d);

    double *hQ = makeQ(a), *hK = makeK(a), *hV = makeV(a);
    size_t qkvBytes = (size_t)a.N * a.d * sizeof(double);
    size_t sBytes = (size_t)a.N * a.N * sizeof(double);

    double *dQ, *dK, *dV, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dK, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dV, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dS, sBytes));
    CUDA_CHECK(cudaMalloc(&dO, qkvBytes));
    CUDA_CHECK(cudaMemcpy(dQ, hQ, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dO, 0, qkvBytes));

    cudaEvent_t startE, stopE;
    dim3 grid((a.N + 15) / 16, (a.N + 15) / 16);
    dim3 block(16, 16);
    dim3 grid_op((a.d + 15) / 16, (a.N + 15) / 16);
    cudaEventCreate(&startE);
    cudaEventCreate(&stopE);

    scores_kernel<<<grid, block>>>(a.N, a.d, scale, dQ, dK, dS);
    softmax_rows_kernel<<<(a.N + 255) / 256, 256>>>(a.N, dS);
    output_kernel<<<grid_op, block>>>(a.N, a.d, dS, dV, dO);
    cudaDeviceSynchronize();

    cudaEventRecord(startE);
    scores_kernel<<<grid, block>>>(a.N, a.d, scale, dQ, dK, dS);
    softmax_rows_kernel<<<(a.N + 255) / 256, 256>>>(a.N, dS);
    output_kernel<<<grid_op, block>>>(a.N, a.d, dS, dV, dO);

    cudaEventRecord(stopE);
    cudaEventSynchronize(stopE);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, startE, stopE);

    double *hO = (double *)malloc(qkvBytes);
    CUDA_CHECK(cudaMemcpy(hO, dO, qkvBytes, cudaMemcpyDeviceToHost));
    double cs = checksum(hO, (size_t)a.N * a.d);

    // output: checksum,time_ms
    printf("%.3f,%.3f\n", cs, (double)ms);
    if ((size_t)a.N * a.d <= 4096)
        dumpOutput(hO, (size_t)a.N * a.d);
    // one line that is easy to parse
    printf("RESULT,program=c1_naive,N=%d,d=%d,time_ms=%.3f,checksum=%.6f\n",
           a.N, a.d, (double)ms, cs);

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
