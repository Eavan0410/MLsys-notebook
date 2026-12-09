#include "matmultKernel.h"

__device__ float GetElement(const Matrix m, int row, int col)
{
    return m.elements[row * m.stride + col];
}
__device__ void SetElement(Matrix m, int row, int col, float value)
{
    m.elements[row * m.stride + col] = value;
}
__device__ Matrix GetSubMatrix(Matrix m, int row, int col, int size)
{
    Matrix sub;
    sub.width = size;
    sub.height = size;
    sub.stride = m.stride;
    sub.elements = &m.elements[m.stride * size * row + size * col];
    return sub;
}

// 16x16 threads compute a 32x32 tile of C, 4 outputs per thread.
// rows of As/Bs are padded by BLOCK_SIZE to avoid bank conflicts
__global__ void MatMulKernel(const Matrix A, const Matrix B, Matrix C)
{
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;
    Matrix Csub = GetSubMatrix(C, blockRow, blockCol, FOOTPRINT_SIZE);

    int row = threadIdx.y;
    int col = threadIdx.x;
    float Cvalue_1 = 0.0f;
    float Cvalue_2 = 0.0f;
    float Cvalue_3 = 0.0f;
    float Cvalue_4 = 0.0f;

    int numTiles = A.width / FOOTPRINT_SIZE;
    for (int m = 0; m < numTiles; ++m)
    {
        Matrix Asub = GetSubMatrix(A, blockRow, m, FOOTPRINT_SIZE);
        Matrix Bsub = GetSubMatrix(B, m, blockCol, FOOTPRINT_SIZE);

        __shared__ float As[FOOTPRINT_SIZE][FOOTPRINT_SIZE + BLOCK_SIZE];
        __shared__ float Bs[FOOTPRINT_SIZE][FOOTPRINT_SIZE + BLOCK_SIZE];

        As[row][col] = GetElement(Asub, row, col);
        As[row][col + BLOCK_SIZE] = GetElement(Asub, row, col + BLOCK_SIZE);
        As[row + BLOCK_SIZE][col] = GetElement(Asub, row + BLOCK_SIZE, col);
        As[row + BLOCK_SIZE][col + BLOCK_SIZE] = GetElement(Asub, row + BLOCK_SIZE, col + BLOCK_SIZE);

        Bs[row][col] = GetElement(Bsub, row, col);
        Bs[row + BLOCK_SIZE][col] = GetElement(Bsub, row + BLOCK_SIZE, col);
        Bs[row][col + BLOCK_SIZE] = GetElement(Bsub, row, col + BLOCK_SIZE);
        Bs[row + BLOCK_SIZE][col + BLOCK_SIZE] = GetElement(Bsub, row + BLOCK_SIZE, col + BLOCK_SIZE);

        __syncthreads();

#pragma unroll
        for (int e = 0; e < FOOTPRINT_SIZE; ++e)
        {
            Cvalue_1 += As[row][e] * Bs[e][col];
            Cvalue_2 += As[row][e] * Bs[e][col + BLOCK_SIZE];
            Cvalue_3 += As[row + BLOCK_SIZE][e] * Bs[e][col];
            Cvalue_4 += As[row + BLOCK_SIZE][e] * Bs[e][col + BLOCK_SIZE];
        }
        __syncthreads();
    }
    SetElement(Csub, row, col, Cvalue_1);
    SetElement(Csub, row, col + BLOCK_SIZE, Cvalue_2);
    SetElement(Csub, row + BLOCK_SIZE, col, Cvalue_3);
    SetElement(Csub, row + BLOCK_SIZE, col + BLOCK_SIZE, Cvalue_4);
}
