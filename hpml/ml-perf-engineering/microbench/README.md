# Microbenchmarks

Small programs used to learn how to measure before measuring anything big.

| Folder | What it measures |
| --- | --- |
| `cpu_dot_product` | One float32 dot product written five ways (C, unrolled C, MKL, Python loop, NumPy). 0.25 FLOP/B, so all memory bound; shows warm-up, `volatile` against dead-code elimination, and why library code (SIMD, threads) wins. |
| `launch_and_transfer` | Vector add on CPU vs GPU: one kernel launch per element vs one launch in total (≈2.5 µs per launch), and explicit `cudaMemcpy` vs `cudaMallocManaged` page migration (≈4.5 GB/s on first touch). |

```bash
gcc -O3 -o dp1 cpu_dot_product/dp1.c && ./dp1 1000000 1000
```
