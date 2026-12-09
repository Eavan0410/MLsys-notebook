import sys
import time
import numpy as np

def dp(N, A, B):
    R = 0.0
    for j in range(0, N):
        R += float(A[j]) * float(B[j])
    return R

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 dp4.py <N> <reps>")
        sys.exit(1)

    N = int(sys.argv[1])
    reps = int(sys.argv[2])

    A = np.ones(N, dtype=np.float32)
    B = np.ones(N, dtype=np.float32)

    total_time = 0.0
    result = 0.0
    
    second_half_start = reps // 2
    valid_reps = reps - second_half_start

    for i in range(reps):
        start = time.perf_counter()
        result = dp(N, A, B)
        end = time.perf_counter()

        if i >= second_half_start:
            total_time += (end - start)

    T = total_time / valid_reps
    B_bw = 8.0 * N / T / 1e9
    F = 2.0 * N / T

    print(f"N: {N} <T>: {T:.6f} sec B: {B_bw:.3f} GB/sec F: {F:.3f} FLOP/sec")
    print(f"R: {float(result):.6f}")
