# ml-perf-engineering

[English](README.md) | **中文**

在一张 NVIDIA L4 上做的 ML 负载性能分析，素材来自哥大高性能机器学习（COMS 6998，2026 秋）的四次作业。

四次作业的题目各不相同：CPU 点积、DistilBERT 训练、CUDA 算子、LLM 推理。回头看，它们其实都在回答同一个问题：
**时间（或显存）花在哪里，该用什么手段对症下药？** 所以我用同一个工具，也就是算术强度和 Roofline 模型，把它们重新组织起来，
而不是当成四份独立的作业。

![roofline](figures/roofline_l4.png)

## 一张表看懂

| 瓶颈类型 | 负载 | 怎么判断的 | 对应手段 | 结果 |
| --- | --- | --- | --- | --- |
| 先保证测得对 | 点积、训练步 | 预热、同步、报告分布 | 正确计时 | 不加 sync 时 forward 看起来 5 ms，实际 106 ms |
| 计算受限 | DistilBERT 训练步 | batch ×8 → 时间 ×6.3，GPU 忙碌 98.6% | 降低计算精度 | AMP 2.86×，TF32 1.82×，`torch.compile` 只有 1.02× |
| 带宽受限 | vector add、matmul、attention | 实际带宽远低于峰值 | 合并访存、片上复用、分块 | 3.06×、1.85×、1.74× |
| 带宽受限（推理） | LLM decode | decode 4 FLOP/B，prefill 512 | 减少权重字节（int4） | decode 速度上限提高 3.2×，KL 0.0088 |
| 显存容量受限 | KV cache | 预留了但没用上的显存 | 分页、前缀共享、调度 | −33%、−52%、吞吐 +19% |

所有数字都是预热后多次运行的中位数。硬件：GCP g2-standard-12，1× NVIDIA L4 24 GB（sm_89），
驱动 580.178，CUDA 12.8，PyTorch 2.9.0。

## 1. 先测对

**点积（HW1）。** 同一个 float32 点积写了五个版本（C 循环、循环展开、MKL、Python 循环、NumPy），
N = 1M 和 300M。点积每 8 字节只做 2 次浮点运算，算术强度 0.25 FLOP/B，远低于 CPU 的 ridge 点（约 6.7），
所以五个版本都是访存受限，差别在于谁更会用内存系统。MKL 用了 SIMD、多个累加器和多线程，1M 时达到 45 GFLOP/s；
Python 循环每个元素要在解释器里花约 240 ns。之后所有测量都遵守：去掉预热、用 `volatile`（GPU 上用同步）防止计算被优化掉、
报告中位数和 p10–p90。

**GPU 计时（HW2）。** CUDA 调用会在 GPU 算完之前就返回。DistilBERT 的 forward 不加
`torch.cuda.synchronize()` 测出来是 5.1 ms，加了是 106 ms，前者只是发射 kernel 的时间。

## 2. 计算受限：DistilBERT 训练（HW2）

在 IMDB 上微调 `distilbert-base-uncased`，batch 32 × 256 token，AdamW，自己写的训练循环。

- **时间分布：** 每步数据 0.7%、forward 32%、backward 59%、optimizer 8%（共 298 ms）。
- **瓶颈判断：** batch 从 8 到 64，步时从 88 ms 涨到 553 ms，几乎成正比；trace 里 GPU 98.6% 的时间在忙，
  CPU 在等同步。所以是计算受限，不是 launch 受限，也不是数据受限。
- **对症的手段：降精度。** TF32 矩阵乘：299.6 → 164.8 ms；AMP（fp16 autocast + GradScaler）：
  299.6 → 104.7 ms（2.86×）。
- **不对症的手段：`torch.compile`。** 只快 1.02×（297.9 → 292.5 ms），编译 2.1 s，约 395 步才回本。
  compile 主要省的是 launch 开销和小算子融合，而这个训练步本来就不卡在这里。
- **数据管线：** `num_workers=0` 时 GPU 会空等下一个 batch。改成 2 后 epoch 从 2.88 s 降到 1.19 s；
  pinned memory + `non_blocking` 拷贝又把数据等待从 229 ms 压到 53 ms。
- **优化器显存：** Adam/AdamW 每个参数多 8 字节状态（这里是 536 MB），SGD 没有。

## 3. 带宽受限：CUDA 算子（HW3）

除 attention 是 fp64 外都是 fp32，用 CUDA events 计时。

- **合并访存：** 原来每个线程负责一段连续区间，同一个 warp 的线程访问的地址相隔几千字节。只把下标改成
  `tid + j * T`，warp 就读 32 个相邻的 float：带宽 72 → 220 GB/s（3.06×，约 L4 峰值的 75%）。
- **片上复用：** 分块矩阵乘里每个线程算 2×2 个输出，shared memory 读取和全局访存量都减半：
  1024² 下 0.942 → 0.510 ms（1.85×）。256² 时反而略慢（0.94×），因为只有 64 个 block，填不满 58 个 SM。
- **launch 开销：** 每个元素发射一次 kernel、加 1000 万个数要 25.5 s（约 2.5 µs/次）；一次发射只要 0.46 ms。
- **Unified Memory：** 用 `cudaMallocManaged` 时首次访问的按需页迁移只有约 4.5 GB/s，比先 `cudaMemcpy` 慢 37×。
- **Attention：** 三个版本校验和一致（N = 2048，d = 64）：naive 版存完整的 N×N 分数矩阵（7.65 ms）；
  online softmax 分块版，思路同 FlashAttention（4.39 ms，1.74×）；cuBLAS GEMM + 自写 softmax（6.96 ms）。
  cuBLAS 版只比 naive 快 10%，因为慢的是 softmax 而不是 GEMM。`src/cuda/attention` 里还有同样思路的 Triton 版本。

## 4. 带宽与容量受限：LLM 推理（HW4）

在 TinyGPT（带 GQA 的 decoder）上从零实现。

- **prefill vs decode：** batch 8、prompt 128 时，prefill 每个权重复用 1,024 次（512 FLOP/B），
  decode 只复用 8 次（4 FLOP/B）。CPU 的 ridge 点是 48.8，所以 prefill 在计算侧、decode 在访存侧：
  4,392 vs 226 tokens/s。
- **少搬字节：量化。** 分组对称 int4 + int4 打包。80 KB 预算内 group size 16 的 KL 最低（0.0088，78,184 字节）。
  加上 scale 每个权重 5 bit，decode 的带宽上限比 16 bit 高 16/5 = 3.2×。用 STE 做量化感知训练，2-bit 的 KL 从 1.82 降到 0.15。
- **剪枝：** Wanda 只在 30% 稀疏度时优于 magnitude。CSR 稀疏矩阵乘要到 99% 稀疏度才比 dense 快，
  因为读下标和随机访存的开销超过了省下的计算。
- **容量：Paged KV Cache。** 引用计数块分配器、vLLM 式分页 cache、copy-on-write 前缀共享。3 条 37 token 的序列，
  分页池需要 128 KiB，连续预留需要 192 KiB（−33%），实际占用只有 60 KiB。前缀共享把占用从 80 KiB 降到 38 KiB（−52%）。
- **调度：** 在共享块预算下模拟 continuous batching。16-slot 块每个请求平均浪费 7.3 个 slot，128-slot 块浪费 62.3 个，
  因此吞吐高 19%、p99 延迟低 19%。

**L4 上的版本：** HW4 是在 CPU 上跑的。[experiments/l4_inference](experiments/l4_inference) 在 L4 上用 HW4 的模型和一个
1.4B 的模型、分别以 fp32 和 bf16 重做 prefill/decode 实验，结果之后补充到这里。

## 代码

```text
src/
├── dot_product/     HW1：C、循环展开、MKL、Python、NumPy 点积
├── training/        HW2：训练步、分阶段计时、profiling、AMP、compile、优化器显存
├── cuda/            HW3：合并访存、寄存器分块矩阵乘、Unified Memory、attention（CUDA / cuBLAS / Triton）
└── inference/       HW4：量化、剪枝、KV cache、paged attention、调度器（带测试）
experiments/
└── l4_inference/    L4 上的 prefill vs decode
figures/             make_figures.py 和上面的图
```

仓库里没有课程提供的文件（题目、autograder、host 端驱动），只有我自己的代码和测量结果。
