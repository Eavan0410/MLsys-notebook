# Where the time goes: a transformer on one GPU

**English** | [中文](README.zh-CN.md)

This project follows one transformer workload on one GPU, from the ops inside a layer, to a full training
step, to LLM inference with a real 14B model. At every level I ask the same question: **is this limited by
compute, by memory bandwidth, or by something outside the GPU?** Every answer is read against the same
roofline, which I measured on this GPU, and every fix is chosen from that answer.

![roofline](figures/roofline.png)

**Main findings**

- A DistilBERT training step runs at 57% of the fp32 compute roof, so the useful lever is precision
  (AMP 2.14×), not graph compilation (`torch.compile` 1.00×).
- LLM decode at batch 1 is limited by reading the weights: a 5.6B model takes 27.3 ms per step, and reading
  its weights once takes 27.7 ms. Only fewer bytes (bf16: 1.95×) or more reuse (batch 32: 22× throughput)
  make it faster.
- A small model never gets close to either roof. Its decode step is mostly the CPU launching ~100 kernels.
  Capturing the step in a CUDA graph makes it 3.8× faster. The same fix gives 1.10× on Qwen3-14B, where
  reading 28 GB of weights already takes most of the time: the gain shrinks as the model grows. My graphed
  Qwen step reaches 83% of the weight-read limit, against 89% for SGLang.
- At long context the KV cache, not the weights, becomes the problem; a paged cache with prefix sharing
  halves its memory.

## 1. Setup and how I measure

All numbers come from one machine: 1× RTX 4090 (48 GB version), driver 595.80, CUDA 13.2, PyTorch 2.13,
Intel Xeon Gold 6530 for the CPU parts.

**The roof.** I timed `W @ X` with an 8192 × 8192 matrix and a growing number of columns. With one column it
only streams `W`, which gives the bandwidth; with thousands of columns it is compute bound.

| dtype | bandwidth | peak | ridge point |
| --- | --- | --- | --- |
| fp32 (TF32 off) | 814 GB/s | 53.8 TFLOP/s | 66 FLOP/B |
| bf16 | 904 GB/s | 154.9 TFLOP/s | 171 FLOP/B |

An op with fewer FLOPs per byte than the ridge point is memory bound; more, and it is compute bound.

**Rules.** Every number is a median over repeated runs after warm-up, with a p10–p90 range in the raw
results. These rules come from mistakes that are easy to make:

- CUDA calls return before the GPU finishes. Timing a DistilBERT forward pass without a sync gave 3.0 ms;
  the real time was 22.6 ms.
- The first cuBLAS call loads kernels and picks an algorithm: 94 ms the first time, 4.4 ms after.
- Each kernel launch costs about 3 µs. Adding 10M numbers with one launch per element took 29.5 s; one launch
  took 0.15 ms. Even 256 elements per launch (14.7 ms for 1M) was slower than the CPU (2.4 ms).
- With unified memory the first touch moves pages on demand: 112 ms for 100M elements, against 1.5 ms after an
  explicit copy.
- Even on a CPU the same idea holds: a dot product has 0.25 FLOP/B, so MKL (SIMD + threads) reaches 50 GFLOP/s
  while a Python loop needs 68 s for 300M elements.
- An optimization only counts if the output is still correct, so every kernel and model change here is
  checked against a reference (max error, matching tokens, or tests).

Code: [microbench](microbench).

## 2. The ops inside a layer

A transformer layer is mostly three kinds of op: elementwise ops (adds, activations, normalization), matrix
multiplies, and attention. I wrote each one by hand to see where it lands on the roof.

| Op | FLOP/B | Before | After | What changed |
| --- | --- | --- | --- | --- |
| Elementwise (vector add) | 0.08 | 191 GB/s (23% of roof) | 741 GB/s (91%) | coalesced access, 3.9× |
| Matrix multiply, 4096² fp32 | ~683 | 7.1 TFLOP/s (13%) | 14.1 TFLOP/s (26%) | 2×2 register blocking, 2.0× |
| Attention, N = 2048, fp64 | — | 4.24 ms | 1.53 ms | online softmax, no N×N matrix, 2.8× |

- **Elementwise ops are memory bound, so only bandwidth matters.** In the first version, threads next to each
  other read addresses thousands of bytes apart. Changing the index to `tid + j * T` lets a warp read 32
  neighbouring floats in one transaction.
- **Matrix multiply sits on the compute side, so reuse matters.** Each thread computes a 2×2 block instead of
  one value, which halves shared-memory loads per multiply-add and global traffic. cuBLAS reaches
  50.6 TFLOP/s (94% of the roof) at the same size, so my kernel is still 3.6× behind: it has no tensor-core
  path, no double buffering and no tuned tile sizes. At 256² my kernel is faster than cuBLAS (3.3 vs
  2.7 TFLOP/s), because at that size fixed costs matter more than the inner loop.
- **Naive attention turns into a memory problem.** It writes the full N×N score matrix and reads it several
  times. Doing the softmax tile by tile with a running max and sum keeps the scores on chip. A version with
  cuBLAS GEMMs is no faster than naive (4.36 ms): the one-thread-per-row softmax over the N×N matrix is the
  slow part, not the GEMMs. The same tiled idea in Triton (fp32) takes 0.20 ms against 0.28 ms for PyTorch
  SDPA at this small size.

Code: [kernels](kernels).

## 3. A training step

Fine-tuning DistilBERT (66M parameters) on IMDB, batch 32 × 256 tokens, AdamW, my own training loop.

**Where it sits on the roof.** The step is backward 58%, forward 31%, optimizer 10%, data loading 0.4%
(73.4 ms in total). Almost all of the FLOPs are the large matrix multiplies from section 2, now with 8,192
tokens per weight. One step is 2.23 TFLOP (6 × weights in linear layers × tokens, plus attention), so the
fp32 step runs at 30.7 TFLOP/s, 57% of the fp32 roof. The batch test agrees: 8× the batch gives 5.2× the time
(26.6 → 139.1 ms), so the GPU is doing real work, not waiting on launches.

**So the lever is a higher roof.**

| Change | Step time | Speed-up |
| --- | --- | --- |
| fp32 | 72.7 ms | 1.00× |
| `torch.compile` | 72.5 ms | 1.00× |
| TF32 matmuls | 54.3 ms | 1.34× |
| AMP (fp16 autocast + GradScaler) | 34.0 ms | 2.14× |

TF32 and fp16 run the matmuls on tensor cores, which raises the compute roof. AMP also cut peak memory from
3.5 GB to 2.6 GB. `torch.compile` mostly removes launch overhead and fuses small ops, and this step was never
limited by those: after a 15 s compile it saves almost nothing per step.

**Keeping the GPU fed.** With one data-loading process the GPU waited 1.7 s per epoch for batches. Two workers
cut that to 0.19 s (epoch 6.3 → 4.8 s), and pinned memory with `non_blocking` copies to 0.06 s. Memory-wise,
AdamW keeps 8 bytes of state per parameter (536 MB here), SGD keeps none.

![training](figures/training_step.png)

Code: [training](training).

## 4. Inference

For inference I switch to decoder-only models, because generation needs causal attention and a KV cache.
I first use my own GPT-style decoder (grouped-query attention, random weights) at two sizes, 101M and 5.6B
(d_model 8192, 8 layers), to read the roofline cleanly. Then I check the conclusions on Qwen3-14B with its
real weights.

### 4.1 Prefill looks like training, decode does not

Prefill processes the whole prompt at once, so like training it reuses each weight over many tokens.
Decode makes one token per sequence per step, so each weight is used only `batch` times.

| 5.6B model, prompt 128 | FLOP/B | Time | Tokens/s |
| --- | --- | --- | --- |
| prefill, batch 8, bf16 | 1024 | 77.1 ms (97% of compute roof) | 13,288 |
| decode, batch 1, fp32 | 0.5 | 27.3 ms (weights read in 27.7 ms) | 37 |
| decode, batch 1, bf16 | 1 | 14.0 ms (weights read in 12.5 ms) | 71 |
| decode, batch 32, bf16 | 32 | 20.4 ms | 1,572 |

At batch 1 a decode step is just reading the weights. More compute would not help. Two things do:

- **Fewer bytes.** bf16 halves the weight bytes and the step time drops by 1.95×. Section 4.5 goes below
  16 bits.
- **More reuse.** Batch 1 → 32 makes each step 1.45× slower but gives 22× more tokens per second.

### 4.2 When the CPU is the limit

The 101M model takes about 2 ms per bf16 decode step at every batch size, while reading its weights takes
only 0.22 ms, and bf16 is no faster than fp32. The profiler shows ~106 kernels per step and the GPU busy
only 14% of the time. The limit is the CPU launching small kernels, the same ~3 µs per launch measured in
section 1, plus PyTorch's own overhead per op.

**Fix: capture the whole decode step in a CUDA graph.** A graph records all the kernels of one step once;
after that the CPU replays them with a single launch. Capturing needs fixed shapes, so I wrote a decode step
with a preallocated KV cache (new keys and values written with `index_copy_`), the position kept as a tensor
on the GPU, and attention over all cache slots with a mask
([static_decode.py](inference/static_decode.py)). I measure three versions so the effect of the cache layout
and the effect of the graph can be told apart:

| bf16, prompt 128, ms per decode step | eager (original) | static cache | static cache + graph | weights read |
| --- | --- | --- | --- | --- |
| 101M, batch 1 | 1.51 | 1.18 | **0.40** (3.8×) | 0.22 |
| 101M, batch 32 | 1.70 | 1.30 | **0.51** (3.3×) | 0.22 |
| 5.6B, batch 1 | 14.03 | 13.90 | **13.70** (1.02×) | 12.47 |
| 5.6B, batch 32 | 20.27 | 16.70 | **16.48** (1.23×) | 12.47 |

In every case the graph gives the same top-1 token as the original model at every step, and 64 generated
tokens are identical. For the small model, generating 64 tokens goes from 681 to 2,556 tokens/s at batch 1.
For the 5.6B model the step was already bandwidth bound, so the graph changes little; its gain at batch 32
comes mostly from the static cache, which avoids copying the whole cache with `torch.cat` every step.

![decode](figures/decode.png)

### 4.3 The same fix on a real model: Qwen3-14B

I repeated the three versions on Qwen3-14B (bf16, real weights, 297-token prompt, 64 new tokens), using
Hugging Face's own model and static cache, and capturing the graph by hand with `torch.cuda.CUDAGraph`
([bench_qwen.py](inference/bench_qwen.py)). A decode step reads 14.0B parameters (28 GB), which takes 30.9 ms
at the measured bandwidth.

| Qwen3-14B, ms per token | batch 1 | batch 8 |
| --- | --- | --- |
| eager, dynamic cache (default HF) | 40.9 | 42.7 |
| eager, static cache | 49.5 | 49.6 |
| static cache + CUDA graph | **37.2** | **39.5** |
| SGLang 0.5.15, no CUDA graph | 35.3 | 37.6 |
| SGLang 0.5.15, CUDA graph | 34.7 | 36.8 |
| weights read once | 30.9 | 30.9 |

- The graph makes the static-cache step 1.33× faster and brings it to 83% of the weight-read limit. Against
  the default dynamic cache the gain is 1.10×, because the static cache attends over all reserved slots and
  adds a few hundred kernels of its own.
- The default HF step launches ~2,300 kernels (40 layers, each with normalization, rotary embedding and
  several small ops). That is why Qwen still gains 10% while my 5.6B model (~200 kernels per step) gains 2%:
  launch overhead depends on the number of kernels, not only on model size.
- Top-1 tokens agree 100% with the default path, and all 64 generated tokens are identical.
- As a reference I ran SGLang's `bench_one_batch` with the same model, prompt length and batch sizes. It
  reaches 89% of the weight-read limit at batch 1, so my graphed step is 7% behind a production engine. Its
  CUDA graph only gives 1.02×, because its eager path already uses fused kernels (FlashInfer attention, fused
  normalization and rotary) and has little launch overhead left to remove. This is the same point from the
  other side: fewer kernels per step, smaller gain from a graph.

Together, 4.2 and 4.3 show when a CUDA graph is worth it: a lot for small models or many small kernels, little
once reading the weights dominates.

### 4.4 The KV cache

Each sequence keeps keys and values for every past token, so memory and traffic grow with context. For the
5.6B model at batch 32, a decode step takes 20.4 ms with 128-token prompts and 32.0 ms with 512.

To manage this memory I implemented the core of a paged KV cache and checked it on a small trained decoder:

- a block allocator with reference counts;
- a paged cache (vLLM-style block tables). Generation through it matches generation without a cache. In the
  test (3 sequences × 37 tokens) it needs a 128 KiB pool instead of 192 KiB for contiguous reservation, and
  only 60 KiB of it is occupied;
- prefix sharing with copy-on-write: occupied memory 80 → 38 KiB (−52%);
- a scheduler that admits requests only when enough blocks are free. With 16-slot blocks it wasted 6.6 slots
  per request instead of 69.5 with 128-slot blocks, giving 34% more throughput and 27% lower p99 latency.

![kv cache](figures/kv_cache_memory.png)

### 4.5 Going below 16 bits

If decode is limited by weight bytes, the next step after bf16 is fewer bits per weight, as long as the model
stays accurate. Accuracy needs a trained model, so this part uses a small trained decoder (102K parameters,
CPU) and measures KL divergence from the original outputs.

- **Group-wise int4.** Symmetric quantization with one scale per group, and two 4-bit codes packed per byte.
  Under an 80 KB budget, group size 16 gave the lowest KL (0.0099). With the scales it is 5 bits per weight,
  so the bandwidth limit on decode is 16 / 5 = 3.2× higher than bf16.
- **Lower still.** At 2 bits post-training quantization breaks the model (KL 1.60). Quantization-aware
  training with a straight-through estimator brings it back to 0.16. At 4 bits it lowered the training loss
  but raised KL (0.018 → 0.062): it fits the data, not the original model's outputs.
- **Pruning helps less.** Removing 50% of the weights hurts more than int4 (KL 0.32). A CSR sparse matmul only
  beats dense somewhere between 50% and 90% sparsity on this CPU, because index reads and scattered access
  cost more than the skipped FLOPs.

Code: [inference](inference) (with tests). `bench_decode.py`, `bench_graphs.py`, `bench_qwen.py` and
`bench_compression.py` produce the numbers in this section.

## 5. What I would check first next time

1. Measure the roof on the actual machine. The fp32 GEMM roof here (53.8 TFLOP/s) is well below the
   datasheet peak.
2. Work out FLOPs per byte before optimizing. It tells you whether to cut bytes, add reuse, or raise the
   compute roof.
3. If the measured time is far from both roofs, look outside the GPU: launch overhead, data loading, sync.
   Count the kernels per step.
4. Check correctness after every change.

## Limitations

- The attention kernels are single-head and fp64, written to learn the idea, not to compete with
  FlashAttention. The Triton vs SDPA timing is one small fp32 case.
- int4 quantization uses fake quantization (weights are dequantized), so the 3.2× is the bandwidth limit, not
  a measured int4 kernel. Quantization, pruning, the paged cache and the scheduler were run on a small model on
  the CPU.
- My own decoder has random weights (timing only). The Qwen3-14B runs use real weights, but my static-cache
  path still attends over all reserved slots, which a paged attention kernel would avoid.
- The RTX 4090 used here is a 48 GB version; its bandwidth and compute match a standard 4090.
- The SGLang numbers come from a second machine of the same type (SGLang image, PyTorch 2.11), so small
  differences against my numbers may be partly hardware.

## Code and reproducing the numbers

```text
microbench/   measurement basics: CPU dot products, kernel launch cost, host-device transfer
kernels/      elementwise, GEMM and attention kernels (CUDA, cuBLAS, Triton)
training/     training step helpers + train_bench.py
inference/    model, static cache + CUDA graph, quantization, pruning, KV caches, scheduler, benchmarks
results/      raw results from the run (JSON / JSON lines and logs)
figures/      make_figures.py and the plots
```

```bash
python3 -m pip install -r requirements.txt
./run_all.sh
(cd inference && python3 -m pytest -q)          # CPU tests for quantization, KV caches, static decode
(cd figures && python3 make_figures.py)
```

Both scripts use `python3` from the active environment and default to `Qwen/Qwen3-14B`. Set `PYTHON` to select another interpreter. To use local weights, set `QWEN_MODEL=./models/Qwen3-14B` for both runs. Relative model paths start at the project directory. Set `MKLROOT` if MKL is outside the selected Python environment.

The SGLang reference is not part of `run_all.sh`, because it needs its own environment:
`./inference/bench_sglang.sh` writes `results/sglang.jsonl`.

Machine-specific path prefixes were removed from the published logs and model metadata. Each benchmark also writes a log next to its results (for example `results/qwen_log.txt`).

## Origin

This project grew out of the four homework assignments of High Performance Machine Learning (COMS 6998,
Columbia, Fall 2026, Dr. Kaoutar El Maghraoui). The homeworks ran on a GCP L4 and on CPUs. For this repo I
reorganized the results around one workload, rewrote the experiments as standalone benchmarks, re-ran
everything on one RTX 4090 machine, and added the larger models, the CUDA graph fix and the Qwen3-14B check.
