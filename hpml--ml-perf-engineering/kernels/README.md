# Kernels

The three kinds of op inside a transformer layer, written by hand. Each file is a complete program:
it builds the inputs, checks the result against a reference, and prints one JSON line per variant
(median and p10–p90 over 20 runs after 3 warm-up runs, timed with CUDA events).

| File | Op type | Variants |
| --- | --- | --- |
| `elementwise/vecadd.cu` | memory bound | strided vs coalesced index mapping |
| `gemm/matmul.cu` | compute side | 16×16 shared-memory tiles, 2×2 register blocking, cuBLAS (256² to 4096²) |
| `attention/attention.cu` | depends on N | naive (full N×N), tiled online softmax, cuBLAS GEMMs + softmax (fp64) |
| `attention/triton_attention.py` | | the tiled version in Triton (fp32) vs PyTorch SDPA |

```bash
make            # from the project root, ARCH=sm_89 by default
./build/matmul
```
