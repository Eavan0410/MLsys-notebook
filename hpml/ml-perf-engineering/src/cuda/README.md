# CUDA kernels

All numbers are from an NVIDIA L4 (sm_89), nvcc 12.8, `-O3 -arch=sm_89`, timed with CUDA events.

| Folder | File | What it shows |
| --- | --- | --- |
| `coalescing` | `vecadd_coalesced.cu` | grid-stride index mapping, 72 → 220 GB/s |
| `matmul` | `matmul_regblock.cu` | shared-memory tiling + 2×2 register blocking, 1.85× at 1024² |
| `unified_memory` | `vecadd_cpu.cpp`, `vecadd_explicit_copy.cu`, `vecadd_managed.cu` | launch overhead and on-demand page migration |
| `attention` | `attn_naive.cu`, `attn_tiled.cu`, `attn_cublas.cu`, `triton_attention.py` | naive vs online-softmax tiled vs cuBLAS vs Triton |

These files are my kernels. The small headers they include (`vecaddKernel.h`, `matmultKernel.h`,
`timer.h`, `common.h`) and the host drivers for Part A came from the course starter and are not copied here.
`triton_attention.py` runs on its own (`python triton_attention.py`).
