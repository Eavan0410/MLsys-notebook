// single-head attention O = softmax(Q K^T / sqrt(d)) V in fp64, three versions:
// naive (full N x N score matrix), tiled with online softmax, cuBLAS GEMMs + softmax
#include "../common.cuh"
#include <cmath>
#include <cublas_v2.h>

#define TILE 64

// S = scale * Q K^T, one thread per element
__global__ void scores_kernel(int N, int d, double scale, const double *Q, const double *K, double *S)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= N || row >= N) return;
    double sum = 0.0;
    for (int t = 0; t < d; ++t) sum += Q[row * d + t] * K[col * d + t];
    S[(size_t)row * N + col] = scale * sum;
}

// safe softmax, one thread per row
__global__ void softmax_rows_kernel(int N, double *S)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    double *s = S + (size_t)row * N;
    double mx = -INFINITY;
    for (int i = 0; i < N; ++i) mx = fmax(mx, s[i]);
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        s[i] = exp(s[i] - mx);
        sum += s[i];
    }
    for (int i = 0; i < N; ++i) s[i] /= sum;
}

// O = P V, one thread per element
__global__ void output_kernel(int N, int d, const double *P, const double *V, double *O)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= d || row >= N) return;
    double sum = 0.0;
    for (int t = 0; t < N; ++t) sum += P[(size_t)row * N + t] * V[t * d + col];
    O[row * d + col] = sum;
}

// one block per query row; keys/values in tiles of TILE, running max m and sum l,
// old partial results are rescaled by alpha = exp(m_old - m_new) when the max grows
__global__ void attn_tiled(int N, int d, double scale, const double *Q, const double *K, const double *V, double *O)
{
    extern __shared__ double smem[];
    double *q_sh = smem;
    double *acc_sh = smem + d;
    double *s_sh = smem + 2 * d;
    __shared__ double m_sh, l_sh, alpha_sh;

    int tid = threadIdx.x;
    int i = blockIdx.x;
    for (int t = tid; t < d; t += blockDim.x) {
        q_sh[t] = Q[i * d + t];
        acc_sh[t] = 0.0;
    }
    if (tid == 0) {
        m_sh = -INFINITY;
        l_sh = 0.0;
    }
    __syncthreads();

    for (int j = 0; j < N; j += TILE) {
        int tile = min(TILE, N - j);
        if (tid < tile) {
            double dot = 0.0;
            for (int t = 0; t < d; ++t) dot += q_sh[t] * K[(j + tid) * d + t];
            s_sh[tid] = scale * dot;
        } else {
            s_sh[tid] = -INFINITY;
        }
        __syncthreads();
        if (tid == 0) {
            double m_tile = -INFINITY;
            for (int t = 0; t < tile; ++t) m_tile = fmax(m_tile, s_sh[t]);
            double m_new = fmax(m_tile, m_sh);
            alpha_sh = exp(m_sh - m_new);
            m_sh = m_new;
        }
        __syncthreads();
        s_sh[tid] = tid < tile ? exp(s_sh[tid] - m_sh) : 0.0;
        __syncthreads();
        if (tid == 0) {
            double l_tile = 0.0;
            for (int t = 0; t < tile; ++t) l_tile += s_sh[t];
            l_sh = l_sh * alpha_sh + l_tile;
        }
        __syncthreads();
        for (int t = tid; t < d; t += blockDim.x) {
            double val = acc_sh[t] * alpha_sh;
            for (int r = 0; r < tile; ++r) val += s_sh[r] * V[(j + r) * d + t];
            acc_sh[t] = val;
        }
        __syncthreads();
    }
    for (int t = tid; t < d; t += blockDim.x) O[i * d + t] = acc_sh[t] / l_sh;
}

int main(int argc, char **argv)
{
    int N = argc > 1 ? atoi(argv[1]) : 2048;
    int d = argc > 2 ? atoi(argv[2]) : 64;
    double scale = 1.0 / sqrt((double)d);

    size_t qkv = (size_t)N * d;
    std::vector<double> hQ(qkv), hK(qkv), hV(qkv), hRef(qkv), hO(qkv);
    srand(0);
    for (size_t i = 0; i < qkv; ++i) {
        hQ[i] = rand() / (double)RAND_MAX - 0.5;
        hK[i] = rand() / (double)RAND_MAX - 0.5;
        hV[i] = rand() / (double)RAND_MAX - 0.5;
    }
    double *Q, *K, *V, *S, *O;
    CUDA_CHECK(cudaMalloc(&Q, qkv * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&K, qkv * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&V, qkv * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&O, qkv * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S, (size_t)N * N * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(Q, hQ.data(), qkv * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(K, hK.data(), qkv * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(V, hV.data(), qkv * sizeof(double), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    cublasCreate(&handle);
    const double one = 1.0, zero = 0.0;

    auto naive = [&] {
        dim3 b(16, 16);
        scores_kernel<<<dim3((N + 15) / 16, (N + 15) / 16), b>>>(N, d, scale, Q, K, S);
        softmax_rows_kernel<<<(N + 255) / 256, 256>>>(N, S);
        output_kernel<<<dim3((d + 15) / 16, (N + 15) / 16), b>>>(N, d, S, V, O);
    };
    auto tiled = [&] {
        attn_tiled<<<N, TILE, (2 * d + TILE) * sizeof(double)>>>(N, d, scale, Q, K, V, O);
    };
    // row-major S = Q K^T is column-major S^T = K Q^T
    auto cublas = [&] {
        cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, N, d, &scale, K, d, Q, d, &zero, S, N);
        softmax_rows_kernel<<<(N + 255) / 256, 256>>>(N, S);
        cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, N, N, &one, V, d, S, N, &zero, O, d);
    };

    const char *names[] = {"naive", "tiled", "cublas"};
    for (int v = 0; v < 3; ++v) {
        auto run = [&] { if (v == 0) naive(); else if (v == 1) tiled(); else cublas(); };
        CUDA_CHECK(cudaMemset(O, 0, qkv * sizeof(double)));
        float first = time_once_ms(run);
        Stats s = time_ms(run);
        CUDA_CHECK(cudaMemcpy(hO.data(), O, qkv * sizeof(double), cudaMemcpyDeviceToHost));
        if (v == 0) hRef = hO;
        double max_err = 0.0;
        for (size_t i = 0; i < qkv; ++i) max_err = fmax(max_err, fabs(hO[i] - hRef[i]));
        printf("{\"bench\": \"attention\", \"variant\": \"%s\", \"N\": %d, \"d\": %d, \"first_run_ms\": %.3f, ",
               names[v], N, d, first);
        print_stats(s);
        printf(", \"max_abs_err_vs_naive\": %.2e}\n", max_err);
    }
    cublasDestroy(handle);
    cudaFree(Q);
    cudaFree(K);
    cudaFree(V);
    cudaFree(S);
    cudaFree(O);
    return 0;
}
