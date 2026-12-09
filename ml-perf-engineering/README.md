# ml-perf-engineering

**English** | [中文](README.zh-CN.md)

A performance study of ML workloads on one NVIDIA L4, built from the four homeworks of
High Performance Machine Learning (COMS 6998, Columbia, Fall 2026).

The homeworks covered different topics: CPU dot products, DistilBERT training, CUDA kernels and LLM
inference. Looking back at them, they all answer the same question: **where does the time (or the
memory) go, and which fix matches that bottleneck?** So I reorganized them around one tool,
arithmetic intensity and the roofline model, instead of keeping them as four separate assignments.

![roofline](figures/roofline_l4.png)

## The idea in one table

| Bottleneck | Workload | How I knew | What fixed it | Result |
| --- | --- | --- | --- | --- |
| Measurement itself | dot product, training step | warm-up, sync, distributions | correct timing first | forward looks like 5 ms without sync, really 106 ms |
| Compute | DistilBERT training step | batch ×8 → time ×6.3, GPU busy 98.6% | lower precision | AMP 2.86×, TF32 1.82×, `torch.compile` only 1.02× |
| Memory bandwidth | vector add, matmul, attention | achieved GB/s far below peak | coalescing, on-chip reuse, tiling | 3.06×, 1.85×, 1.74× |
| Memory bandwidth (inference) | LLM decode | 4 FLOP/B vs 512 for prefill | fewer weight bytes (int4) | 3.2× higher decode limit, KL 0.0088 |
| Memory capacity | KV cache | reserved but unused memory | paging, prefix sharing, scheduling | −33%, −52%, +19% throughput |

Every number is a median over repeated runs after warm-up. Hardware: GCP g2-standard-12,
1× NVIDIA L4 24 GB (sm_89), driver 580.178, CUDA 12.8, PyTorch 2.9.0.

## 1. Measure correctly first

**Dot product (HW1).** Five versions of a float32 dot product (C loop, unrolled C, MKL, Python loop,
NumPy) at N = 1M and 300M. A dot product does 2 FLOPs per 8 bytes, so its intensity is 0.25 FLOP/B,
far below the CPU ridge point (≈6.7 FLOP/B). All five are memory bound; the differences between them
come from how well each one uses the memory system. MKL uses SIMD, several accumulators and
several threads, and gets 45 GFLOP/s at 1M, while the Python loop spends ~240 ns per element in the
interpreter. Timing rules I used from here on: drop warm-up runs, use `volatile` (or a sync on GPU) so
the work cannot be skipped, and report a median with a p10–p90 range.

**GPU timing (HW2).** CUDA calls return before the GPU finishes. Timing the DistilBERT forward pass
without `torch.cuda.synchronize()` gave 5.1 ms; with sync it was 106 ms. The first number is just the
launch time. All GPU numbers below use either sync + `perf_counter` or CUDA events.

## 2. Compute bound: training DistilBERT (HW2)

Fine-tuning `distilbert-base-uncased` on IMDB, batch 32 × 256 tokens, AdamW, own training loop.

- **Where the time goes.** Per step: data 0.7%, forward 32%, backward 59%, optimizer 8% (298 ms total).
- **Which bottleneck.** Doubling the batch almost doubles the step time (8 → 64: 88 → 553 ms), and the
  profiler trace shows the GPU busy 98.6% of the time with the CPU waiting on sync. So the step is
  compute bound, not launch bound or input bound.
- **Fix that matches: lower precision.** TF32 matmuls: 299.6 → 164.8 ms. AMP (fp16 autocast + GradScaler):
  299.6 → 104.7 ms (2.86×).
- **Fix that does not match: `torch.compile`.** Only 1.02× faster (297.9 → 292.5 ms) with 2.1 s of
  compile time, so it pays off after about 395 steps. Compile mainly removes launch overhead and fuses
  small ops, and this step was never limited by those.
- **Input pipeline.** With `num_workers=0` the GPU sat idle while the next batch was prepared.
  `num_workers=2` cut the epoch from 2.88 s to 1.19 s; pinned memory + `non_blocking` copies cut
  data waiting further, from 229 ms to 53 ms.
- **Optimizer memory.** Adam/AdamW keep 8 bytes of state per parameter (536 MB here), SGD keeps none.

![training](figures/training_step.png)

## 3. Bandwidth bound: CUDA kernels (HW3)

All fp32 except attention (fp64), timed with CUDA events.

- **Coalescing.** In the first vector add each thread owned a contiguous chunk, so threads in a warp
  read addresses thousands of bytes apart. Changing only the index to `tid + j * T` makes a warp read
  32 neighbouring floats: 72 → 220 GB/s (3.06×, about 75% of the L4 peak).
- **Reuse on chip.** Tiled matmul where each thread computes a 2×2 block instead of one value. Shared
  memory loads per multiply-add and global traffic both halve: 0.942 → 0.510 ms at 1024² (1.85×).
  At 256² it is slightly slower (0.94×): only 64 blocks for 58 SMs, not enough work.
- **Launch overhead.** Adding 10M numbers with one kernel launch per element takes 25.5 s
  (≈2.5 µs per launch); one launch for all of them takes 0.46 ms.
- **Unified memory.** With `cudaMallocManaged` the first-touch page migration runs at only ~4.5 GB/s,
  37× slower than the same kernel after an explicit `cudaMemcpy`.
- **Attention.** Three versions with the same checksum (N = 2048, d = 64): naive (stores the full
  N×N score matrix, 7.65 ms), tiled with online softmax like FlashAttention (4.39 ms, 1.74×), and
  cuBLAS GEMMs + my softmax (6.96 ms). cuBLAS is only 10% faster than naive because the softmax,
  not the GEMM, is the slow part. A Triton version with the same online softmax is in `src/cuda/attention`.

## 4. Bandwidth and capacity bound: LLM inference (HW4)

Built from scratch on TinyGPT (decoder with grouped-query attention).

- **Prefill vs decode.** With batch 8 and a 128-token prompt, prefill reuses each weight over 1,024
  tokens (512 FLOP/B) while decode reuses it over 8 tokens (4 FLOP/B). On the CPU roofline
  (ridge 48.8 FLOP/B) that puts prefill on the compute side and decode on the memory side:
  4,392 vs 226 tokens/s.
- **Fewer bytes: quantization.** Group-wise symmetric int4 with int4 packing. Under an 80 KB budget,
  group size 16 had the lowest KL (0.0088, 78,184 bytes). With scales it is 5 bits per weight, so the
  bandwidth limit on decode speed is 16/5 = 3.2× higher than 16-bit. Quantization-aware training with
  a straight-through estimator brought 2-bit KL from 1.82 down to 0.15.
- **Pruning.** Wanda beat magnitude pruning only at 30% sparsity. CSR sparse matmul was slower than
  dense until 99% sparsity, because index reads and scattered access cost more than the skipped FLOPs.
- **Capacity: paged KV cache.** Reference-counted block allocator, vLLM-style paged cache and
  copy-on-write prefix sharing. For 3 sequences of 37 tokens, the paged pool needs 128 KiB instead of
  192 KiB for contiguous reservation (−33%), and only 60 KiB of it is occupied. Prefix sharing cut
  occupied memory from 80 KiB to 38 KiB (−52%).
- **Scheduling.** Simulated continuous batching under a shared block budget: 16-slot blocks waste
  7.3 slots per request vs 62.3 for 128-slot blocks, which gives 19% more throughput and 19% lower
  p99 latency.

![kv cache](figures/kv_cache_memory.png)

**On the L4.** HW4 ran on a CPU. [experiments/l4_inference](experiments/l4_inference) repeats the
prefill/decode study on the L4 with the HW4 model and a 1.4B model, in fp32 and bf16. Results will be
added here.

## Code

```text
src/
├── dot_product/     HW1: C, unrolled C, MKL, Python, NumPy dot products
├── training/        HW2: training step, per-phase timing, profiling, AMP, compile, optimizer memory
├── cuda/            HW3: coalescing, register-blocked matmul, unified memory, attention (CUDA, cuBLAS, Triton)
└── inference/       HW4: quantization, pruning, KV caches, paged attention, scheduler (+ tests)
experiments/
└── l4_inference/    prefill vs decode on the L4
figures/             make_figures.py and the plots above
```

```bash
cd src/inference && python -m pytest -q        # CPU only
cd experiments/l4_inference && python run_l4.py
cd figures && python make_figures.py
```

Course starter files (handouts, autograders, host drivers) are not included; this repo has my own
code and measurements.
