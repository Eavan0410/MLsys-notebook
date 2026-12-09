#include "common.h"
#define TILE 64

__global__ void attn_tiled(int N, int d, double scale,
                           const double *Q, const double *K, const double *V, double *O)
{
    extern __shared__ double smem[];
    double *q_sh = smem;
    double *acc_sh = smem + d;
    double *s_sh = smem + 2 * d;

    __shared__ double m_sh;
    __shared__ double l_sh;
    __shared__ double alpha_sh;

    int tid = threadIdx.x;
    int i = blockIdx.x;

    for (int t = tid; t < d; t += blockDim.x)
    {
        q_sh[t] = Q[i * d + t];
        acc_sh[t] = 0.0;
        if (t == 0)
        {
            m_sh = -INFINITY;
            l_sh = 0.0;
        }
    }
    __syncthreads();
    for (int j = 0; j < N; j = j + TILE)
    {
        int tile_size = min(TILE, N - j);
        if (tid < tile_size)
        {
            int keyid = j + tid;
            double dot = 0.0;
            for (int t = 0; t < d; t = t + 1)
            {
                dot = dot + q_sh[t] * K[keyid * d + t];
            }
            s_sh[tid] = scale * dot;
        }
        else
        {
            s_sh[tid] = -INFINITY;
        }
        __syncthreads();
        if (tid == 0)
        {
            double m_tile = -INFINITY;
            for (int t = 0; t < tile_size; ++t)
            {
                if (s_sh[t] > m_tile)
                    m_tile = s_sh[t];
            }
            double m_new = max(m_tile, m_sh);
            alpha_sh = exp(m_sh - m_new);
            m_sh = m_new;
        }
        __syncthreads();
        if (tid < tile_size)
        {
            s_sh[tid] = exp(s_sh[tid] - m_sh);
        }
        else
        {
            s_sh[tid] = 0.0;
        }

        __syncthreads();
        if (tid == 0)
        {
            double l_tile = 0.0;
            for (int t = 0; t < tile_size; ++t)
            {
                l_tile = s_sh[t] + l_tile;
            }
            l_sh = l_sh * alpha_sh + l_tile;
        }
        __syncthreads();
        for (int t = tid; t < d; t = t + blockDim.x)
        {
            double val = acc_sh[t] * alpha_sh;
            for (int r = 0; r < tile_size; ++r)
            {
                val = val + s_sh[r] * V[(j + r) * d + t];
            }
            acc_sh[t] = val;
        }
        __syncthreads();
    }
    for (int t = tid; t < d; t = t + blockDim.x)
    {
        O[i * d + t] = acc_sh[t] / l_sh;
    }
}

int main(int argc, char **argv)
{
    AttnDims a = parseDims(argc, argv);
    double scale = 1.0 / sqrt((double)a.d);

    double *hQ = makeQ(a), *hK = makeK(a), *hV = makeV(a);
    size_t qkvBytes = (size_t)a.N * a.d * sizeof(double);

    double *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dK, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dV, qkvBytes));
    CUDA_CHECK(cudaMalloc(&dO, qkvBytes));
    CUDA_CHECK(cudaMemcpy(dQ, hQ, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, qkvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dO, 0, qkvBytes));

    cudaEvent_t startE, stopE;
    cudaEventCreate(&startE);
    cudaEventCreate(&stopE);

    int grid = a.N;
    int block = TILE;
    size_t shmemByte = (size_t)(2 * a.d + TILE) * sizeof(double);
    attn_tiled<<<grid, block, shmemByte>>>(a.N, a.d, scale, dQ, dK, dV, dO);
    cudaDeviceSynchronize();

    cudaEventRecord(startE);
    attn_tiled<<<grid, block, shmemByte>>>(a.N, a.d, scale, dQ, dK, dV, dO);
    cudaEventRecord(stopE);
    cudaEventSynchronize(stopE);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, startE, stopE);

    double *hO = (double *)malloc(qkvBytes);
    CUDA_CHECK(cudaMemcpy(hO, dO, qkvBytes, cudaMemcpyDeviceToHost));
    double cs = checksum(hO, (size_t)a.N * a.d);

    printf("%.3f,%.3f\n", cs, (double)ms);
    if ((size_t)a.N * a.d <= 4096)
        dumpOutput(hO, (size_t)a.N * a.d);
    printf("RESULT,program=c2_tiled,N=%d,d=%d,time_ms=%.3f,checksum=%.6f\n",
           a.N, a.d, (double)ms, cs);

    free(hQ);
    free(hK);
    free(hV);
    free(hO);
    cudaFree(dQ);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dO);
    return 0;
}
