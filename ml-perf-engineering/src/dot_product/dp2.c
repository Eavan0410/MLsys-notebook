#include <stdio.h>
#include <stdlib.h>
#include <time.h>

float dpunroll(long N, float *pA, float *pB) {
    float R = 0.0;
    int j;
    for (j = 0; j < N; j += 4)
        R += pA[j] * pB[j] + pA[j + 1] * pB[j + 1] + 
             pA[j + 2] * pB[j + 2] + pA[j + 3] * pB[j + 3];
    return R;
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s <N> <reps>\n", argv[0]);
        return 1;
    }

    long N = atol(argv[1]);
    int reps = atoi(argv[2]);

    float *pA = (float *)malloc(N * sizeof(float));
    float *pB = (float *)malloc(N * sizeof(float));
    if (pA == NULL || pB == NULL) {
        printf("Memory allocation failed!\n");
        return 1;
    }

    for (long i = 0; i < N; i++) {
        pA[i] = 1.0f;
        pB[i] = 1.0f;
    }

    double total_time = 0.0;
    volatile float result = 0.0;
    
    int second_half_start = reps / 2;
    int valid_reps = reps - second_half_start;
    struct timespec start, end;

    for (int i = 0; i < reps; i++) {
        clock_gettime(CLOCK_MONOTONIC, &start);
        result = dpunroll(N, pA, pB);
        clock_gettime(CLOCK_MONOTONIC, &end);

        if (i >= second_half_start) {
            double time_taken = (end.tv_sec - start.tv_sec) + 
                                (end.tv_nsec - start.tv_nsec) / 1e9;
            total_time += time_taken;
        }
    }

    double T = total_time / valid_reps;
    double B = 8.0 * N / T / 1e9;
    double F = 2.0 * N / T;

    printf("N: %ld <T>: %.6f sec B: %.3f GB/sec F: %.3f FLOP/sec\n", N, T, B, F);
    printf("R: %.6f\n", (float)result);

    free(pA);
    free(pB);

    return 0;
}
