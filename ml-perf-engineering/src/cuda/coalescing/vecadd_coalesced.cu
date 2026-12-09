#include "vecaddKernel.h"

// grid-stride loop: at step j thread tid reads tid + j*T,
// so a warp reads 32 consecutive floats (one 128B transaction)
__global__ void AddVectors(const float *A, const float *B, float *C, int valuesPerThread)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int T = blockDim.x * gridDim.x; // total number of threads in the grid

    for (int j = 0; j < valuesPerThread; ++j)
    {
        int idx = tid + j * T;
        C[idx] = A[idx] + B[idx];
    }
}
