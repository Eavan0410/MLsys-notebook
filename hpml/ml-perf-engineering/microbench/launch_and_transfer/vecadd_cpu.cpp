#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

static void addArrays(long n, const float *x, const float *y, float *z) {
    for (long i = 0; i < n; ++i) {
        z[i] = x[i] + y[i];
    }
}

int main(int argc, char **argv)
{
    std::vector<int> Ks;
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) Ks.push_back(atoi(argv[i]));
    } else {
        Ks = {1, 5, 10, 50, 100};
    }
    for (size_t idx = 0; idx < Ks.size(); ++idx) {
        int K = Ks[idx];
        long n = (long)K * 1000000L;

        float *x = (float *)malloc(n * sizeof(float));
        float *y = (float *)malloc(n * sizeof(float));
        float *z = (float *)malloc(n * sizeof(float));
        for (long i = 0; i < n; ++i) { x[i] = 1.0f; y[i] = 2.0f; }

        auto t0 = std::chrono::high_resolution_clock::now();
        addArrays(n, x, y, z);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double checksum = 0.0;
        for (long i = 0; i < n; ++i) checksum += z[i];
        bool correct = (checksum == 3.0 * (double)n);

        printf("{\"bench\": \"launch\", \"memory\": \"cpu\", \"K\": %d, \"ms\": %.3f, \"correct\": %s}\n",
               K, ms, correct ? "true" : "false");

        free(x); free(y); free(z);
    }
    return 0;
}
