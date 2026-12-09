# Where the time goes: a transformer on one GPU

**English** | [中文](README.zh-CN.md)

This project follows one transformer workload on one NVIDIA L4, from the ops inside a layer, to a full
training step, to LLM inference. At every level I ask the same question: **is this limited by compute,
by memory bandwidth, or by something outside the GPU?** Every answer is read against the same roofline,
which I measured on this GPU, and every optimization is chosen from that answer.

![roofline](figures/roofline.png)

**Main findings**

- A training step is about 60% of the fp32 compute roof, so the useful lever is precision
  (AMP 2.86×), not graph compilation (`torch.compile` 1.02×).
- LLM decode at batch 1 runs at 99% of the bandwidth roof. Only fewer bytes (bf16: 1.88×) or more reuse
  (batch 32: 20× throughput) make it faster.
- A small model never reaches either roof: the GPU is busy 21% of the time because the CPU cannot launch
  kernels fast enough.
- At long context the KV cache, not the weights, becomes the problem; a paged cache with prefix sharing
  cuts its memory by half.

## 1. Setup and how I measure

1× NVIDIA L4 24 GB (sm_89) on GCP g2-standard-12, driver 580.178, CUDA 12.8, PyTorch 2.9.0.

**The roof.** I timed `W @ X` with an 8192 × 8192 matrix and a growing number of columns. With one
column it only streams `W`, which gives the bandwidth; with thousands it is compute bound.

| dtype | bandwidth | peak | ridge point |
| --- | --- | --- | --- |
| fp32 (TF32 off) | 250 GB/s | 12.2 TFLOP/s | 49 FLOP/B |
| bf16 | 270 GB/s | 70.3 TFLOP/s | 261 FLOP/B |

An op with fewer FLOPs per byte than the ridge point is memory bound; more, and it is compute bound.

**Rules.** Every number is a median over repeated runs after warm-up, with a p10–p90 range in the raw
results. I learned these rules from mistakes that are easy to make:

- CUDA calls return before the GPU finishes. Timing a forward pass without a sync gave 5.1 ms; the real
  time was 106 ms.
- The first cuBLAS call loads kernels and picks an algorithm: 40 ms the first time, 7 ms after.
- Each kernel launch costs about 2.5 µs. Adding 10M numbers with one launch per element took 25 s; one
  launch took 0.46 ms.
- An optimization only counts if the output is still correct, so every kernel and model change here is
  checked against a reference (checksums, max error, or tests).

The small programs behind these rules are in [microbench](microbench).

## 2. The ops inside a layer

A transformer layer is mostly three kinds of op: elementwise ops (adds, activations, normalization),
matrix multiplies, and attention. I wrote each one by hand in CUDA to see where it lands on the roof.

| Op | FLOP/B | Before | After | What changed |
| --- | --- | --- | --- | --- |
| Elementwise (vector add) | 0.08 | 72 GB/s (29% of roof) | 220 GB/s (88%) | coalesced access |
| Matrix multiply, 1024² | ~171 | 2.3 TFLOP/s (19%) | 4.2 TFLOP/s (34%) | 2×2 register blocking |
| Attention, N = 2048 | — | 7.65 ms | 4.39 ms (1.74×) | online softmax, no N×N matrix |

- **Elementwise ops are memory bound, so only bandwidth matters.** In the first version, threads next to
  each other read addresses thousands of bytes apart. Changing the index to `tid + j * T` lets a warp read
  32 neighbouring floats in one transaction.
- **Matrix multiply sits on the compute side, so reuse matters.** Each thread computes a 2×2 block instead
  of one value, which halves shared-memory loads per multiply-add and global traffic. At 256² it is
  slightly slower: 64 blocks cannot fill 58 SMs. cuBLAS reaches 12.2 TFLOP/s on large matrices (that is
  how the roof was measured), so there is still a ~3× gap.
- **Naive attention turns into a memory problem.** It writes the full N×N score matrix (32 MB) and reads
  it several times. Doing the softmax tile by tile with a running max and sum keeps scores on chip. A
  version with cuBLAS GEMMs was only 10% faster than naive, because the softmax was the slow part, not the
  GEMMs. A Triton version of the tiled kernel is included too.

Code: [kernels](kernels).

## 3. A training step

Fine-tuning DistilBERT (66M parameters) on IMDB, batch 32 × 256 tokens, AdamW, my own training loop.

**Where it sits on the roof.** The step is backward 59%, forward 32%, optimizer 8%, data loading 0.7%
(298 ms in total). Almost all of the FLOPs are the large matrix multiplies from section 2, now with
8,192 tokens per weight. I estimate about 2.2 TFLOP per step (6 × non-embedding parameters × tokens,
plus attention), which is 7.4 TFLOP/s, about 60% of the fp32 roof. Two checks agree: doubling the batch
almost doubles the step time (batch 8 → 64: 88 → 553 ms), and the profiler shows the GPU busy 98.6% of
the time.

**So the lever is a higher roof.**

| Change | Step time | Speed-up |
| --- | --- | --- |
| fp32 | 299.6 ms | 1.00× |
| `torch.compile` | 292.5 ms | 1.02× |
| TF32 matmuls | 164.8 ms | 1.82× |
| AMP (fp16 autocast + GradScaler) | 104.7 ms | 2.86× |

TF32 and fp16 run the matmuls on tensor cores, which raises the compute roof. `torch.compile` mostly
removes launch overhead and fuses small ops, and this step was never limited by those, so it only pays
for its 2.1 s compile time after about 395 steps.

**Keeping the GPU fed.** With one data-loading process the GPU waited for each batch; two workers cut the
epoch from 2.88 s to 1.19 s, and pinned memory with `non_blocking` copies cut the wait from 229 to 53 ms.
Memory-wise, Adam keeps 8 bytes of state per parameter (536 MB here), SGD keeps none.

![training](figures/training_step.png)

Code: [training](training).

## 4. Inference

For inference I switch from DistilBERT to a decoder-only model, because generation needs causal
attention and a KV cache. The layers are built from the same three ops as before, and the profiler
confirms that matrix multiplies are still most of the work: 90–97% of GPU kernel time on the 1.4B model,
in both prefill and decode. What changes is how many tokens share each weight. I used a GPT-style
decoder with grouped-query attention at two sizes, 100M and 1.4B parameters (d_model 4096, 8 layers,
32 query / 8 KV heads), with random weights since only timing matters here.

### 4.1 Prefill looks like training, decode does not

Prefill processes the whole prompt at once, so like training it reuses each weight over many tokens.
Decode makes one token per sequence per step, so each weight is used only `batch` times.

| 1.4B, prompt 128 | FLOP/B | Time | Tokens/s |
| --- | --- | --- | --- |
| prefill, batch 32, bf16 | 4096 | 226 ms (73% of compute roof) | 18,120 |
| decode, batch 1, fp32 | 0.5 | 22.9 ms (99% of bandwidth roof) | 44 |
| decode, batch 1, bf16 | 1 | 12.2 ms | 82 |
| decode, batch 32, bf16 | 32 | 19.7 ms | 1,627 |

At batch 1 a decode step is just reading the weights: 22.9 ms against 22.6 ms to read 5.6 GB at
250 GB/s. More compute would not help. Two things do:

- **Fewer bytes.** bf16 halves the weight bytes and the step time drops by 1.88×. Going below 16 bits
  is the subject of 4.4.
- **More reuse.** Batch 1 → 32 makes each step 1.6× slower but gives 20× more tokens per second.

### 4.2 Falling below the roof

The 100M model takes 3.3–3.6 ms per bf16 decode step at batch 1, 8 and 32, while reading its weights
takes only 0.7 ms, and bf16 is no faster than fp32 (3.33 vs 3.07 ms). The profiler shows about 106
kernels per step and the GPU busy only 21% of the time. The limit is the CPU dispatching small kernels,
the same overhead measured in section 1. Fewer bytes cannot fix this; CUDA Graphs or `torch.compile`
would.

![decode](figures/decode.png)

### 4.3 The KV cache

Each sequence keeps keys and values for every past token, so memory and traffic grow with context. For
the 1.4B model at batch 32, a decode step takes 19.7 ms with 128-token prompts and 39.8 ms with 512.
At 512 the cache is 512 MiB in bf16, and the simple contiguous cache uses `torch.cat`, which copies the
whole thing every step.

To manage this memory I implemented the core of a paged KV cache:

- a block allocator with reference counts;
- a paged cache (vLLM-style block tables), which needs 128 KiB instead of 192 KiB for contiguous
  reservation in my test (3 sequences × 37 tokens), with only 60 KiB actually occupied;
- prefix sharing with copy-on-write, which cut occupied memory from 80 to 38 KiB (−52%);
- a scheduler that admits requests only when enough blocks are free. With 16-slot blocks it wasted
  7.3 slots per request instead of 62.3 with 128-slot blocks, giving 19% more throughput and 19% lower
  p99 latency.

![kv cache](figures/kv_cache_memory.png)

### 4.4 Going below 16 bits

If decode is limited by weight bytes, the next step after bf16 is fewer bits per weight, as long as the
model stays accurate. Accuracy needs a trained model, so this part uses a small trained decoder
(100K parameters, CPU) and measures KL divergence from the original outputs.

- **Group-wise int4.** Symmetric quantization with one scale per group, and two 4-bit codes packed per
  byte. Under a size budget, group size 16 gave the lowest KL (0.0088). With the scales it is 5 bits per
  weight, so the bandwidth limit on decode is 16 / 5 = 3.2× higher than bf16.
- **Lower still.** At 2 bits post-training quantization breaks the model (KL 1.82). Quantization-aware
  training with a straight-through estimator brings it back to 0.15.
- **Pruning helps less.** Removing 50% of the weights hurt more than int4, and a CSR sparse matmul was
  only faster than dense at 99% sparsity, because index reads and scattered access cost more than the
  skipped FLOPs.

Code: [inference](inference) (with tests; `bench_l4.py` produces the numbers in 4.1–4.3).

## 5. What I would check first next time

1. Measure the roof on the actual machine; datasheet peaks were 2.5× higher than what fp32 GEMM reached.
2. Work out FLOPs per byte before optimizing. It tells you whether to cut bytes, add reuse, or raise the
   compute roof.
3. If the measured time is far from both roofs, look outside the GPU: launch overhead, data loading, sync.
4. Check correctness after every change.

## Limitations

- The attention kernels are single-head and fp64, written to learn the idea, not to compete with
  FlashAttention. The Triton vs PyTorch SDPA timing is one small fp32 case.
- int4 quantization uses fake quantization (weights are dequantized), so the 3.2× is the bandwidth limit,
  not a measured int4 kernel. Quantization, pruning, the paged cache and the scheduler were run on a small
  model on the CPU.
- The inference models on the L4 have random weights (timing only), and without CUDA Graphs or a paged
  attention kernel decode is slower than in a real engine such as vLLM.
- The kernel numbers come from single runs, and AMP was checked for speed and memory but not accuracy.

## Code and reproducing the numbers

```text
microbench/   measurement basics: CPU dot products, kernel launch cost, host-device transfer
kernels/      elementwise, GEMM and attention kernels (CUDA, cuBLAS, Triton)
training/     training step helpers + train_bench.py
inference/    model, quantization, pruning, KV caches, paged cache, scheduler, bench_l4.py
results/      raw results from the L4 (JSON lines / JSON)
figures/      make_figures.py and the plots
```

```bash
pip install -r requirements.txt
./run_all.sh                            # every number in this README, ~45 min on an RTX 4090 machine
cd inference && python -m pytest -q     # CPU tests for quantization, KV caches, scheduler
cd figures && python make_figures.py
```

## Origin

This project grew out of the four homework assignments of High Performance Machine Learning
(COMS 6998, Columbia, Fall 2026, Dr. Kaoutar El Maghraoui). I reorganized the results around one
workload, moved the inference experiments from the CPU to the L4, and added the larger model, the bf16
runs and the profiler analysis. Course starter files (handouts, autograders, host drivers) are not included.
