# Microbenchmarks

Small programs used to learn how to measure before measuring anything big.

| Folder | What it measures |
| --- | --- |
| `cpu_dot_product` | One float32 dot product written five ways (C, unrolled C, MKL, Python loop, NumPy). 0.25 FLOP/B, so all memory bound; shows warm-up, `volatile` against dead-code elimination, and why library code (SIMD, threads) wins. |
| `launch_and_transfer` | Vector add on the CPU and on the GPU with one launch per element, per 256 elements, or one launch in total; and explicit `cudaMemcpy` vs `cudaMallocManaged` page migration on first touch. |

```bash
gcc -O3 -o dp1 cpu_dot_product/dp1.c && ./dp1 1000000 1000
make && ./build/launch_transfer      # from the project root
```
