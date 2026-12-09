# Kernels

The three kinds of op inside a transformer layer, written by hand in CUDA (and Triton).
NVIDIA L4 (sm_89), nvcc 12.8, `-O3 -arch=sm_89`, timed with CUDA events.

| Folder | Op type | Files | Result |
| --- | --- | --- | --- |
| `elementwise` | memory bound | `vecadd_coalesced.cu` | grid-stride indexing, 72 → 220 GB/s |
| `gemm` | compute side | `matmul_regblock.cu` | shared-memory tiles + 2×2 register blocking, 1.85× at 1024² |
| `attention` | depends on N | `attn_naive.cu`, `attn_tiled.cu`, `attn_cublas.cu`, `triton_attention.py` | online-softmax tiling avoids the N×N matrix, 1.74× |

The small headers these files include (`vecaddKernel.h`, `matmultKernel.h`, `common.h`) and the host
drivers came with the course starter code and are not copied here. `triton_attention.py` runs on its own.
