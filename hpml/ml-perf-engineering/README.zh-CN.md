# 时间花在哪：一张 GPU 上的 Transformer

[English](README.md) | **中文**

这个项目在一张 NVIDIA L4 上跟踪同一类 Transformer 负载：从一层里的基本算子，到完整的训练步，再到 LLM 推理。
每一层都问同一个问题：**它受计算限制、受显存带宽限制，还是卡在 GPU 之外？** 所有答案都对照同一条在这张 GPU 上实测的
Roofline，每个优化手段都根据这个答案来选。

![roofline](figures/roofline.png)

**主要结论**

- 训练步达到 fp32 算力上限的约 60%，所以有用的手段是降精度（AMP 2.86×），而不是图编译（`torch.compile` 1.02×）。
- batch 1 的 LLM decode 达到带宽上限的 99%，只有减少字节（bf16：1.88×）或增加复用（batch 32：吞吐 20×）才能变快。
- 小模型两条上限都碰不到：GPU 只有 21% 的时间在忙，因为 CPU 发射 kernel 跟不上。
- 长上下文时问题从权重变成了 KV cache；分页 cache 加前缀共享把它的显存减半。

## 1. 环境与测量方法

1× NVIDIA L4 24 GB（sm_89），GCP g2-standard-12，驱动 580.178，CUDA 12.8，PyTorch 2.9.0。

**上限（roof）。** 用 8192 × 8192 的矩阵 `W` 乘一个列数逐渐增加的 `X` 来计时。只有一列时基本就是把 `W` 读一遍，
得到带宽；列数到几千时变成计算受限，得到算力峰值。

| 精度 | 带宽 | 峰值算力 | ridge 点 |
| --- | --- | --- | --- |
| fp32（关闭 TF32） | 250 GB/s | 12.2 TFLOP/s | 49 FLOP/B |
| bf16 | 270 GB/s | 70.3 TFLOP/s | 261 FLOP/B |

算术强度低于 ridge 点的算子受带宽限制，高于它的受计算限制。

**规则。** 所有数字都是预热后多次运行的中位数，原始结果里有 p10–p90。这些规则都来自很容易犯的错误：

- CUDA 调用会在 GPU 算完前返回。不加同步测 forward 是 5.1 ms，实际是 106 ms。
- 第一次调用 cuBLAS 要加载 kernel、选算法：第一次 40 ms，之后 7 ms。
- 每次 kernel 发射约 2.5 µs。每个元素发射一次 kernel 加 1000 万个数要 25 s，一次发射只要 0.46 ms。
- 优化之后结果必须还是对的，所以这里每个 kernel 和模型改动都和参考实现对比过（校验和、最大误差或测试）。

这些规则背后的小程序在 [microbench](microbench)。

## 2. 一层里的算子

Transformer 的一层主要由三类算子组成：逐元素运算（加法、激活、归一化）、矩阵乘、attention。我用 CUDA 手写了每一类，
看它们落在 Roofline 的什么位置。

| 算子 | FLOP/B | 优化前 | 优化后 | 改了什么 |
| --- | --- | --- | --- | --- |
| 逐元素（vector add） | 0.08 | 72 GB/s（上限的 29%） | 220 GB/s（88%） | 合并访存 |
| 矩阵乘，1024² | 约 171 | 2.3 TFLOP/s（19%） | 4.2 TFLOP/s（34%） | 2×2 寄存器分块 |
| Attention，N = 2048 | — | 7.65 ms | 4.39 ms（1.74×） | online softmax，不存 N×N 矩阵 |

- **逐元素运算受带宽限制，只看带宽。** 第一版里相邻线程访问的地址相隔几千字节。把下标改成 `tid + j * T` 后，
  一个 warp 一次就能读 32 个相邻的 float。
- **矩阵乘在计算侧，关键是复用。** 每个线程算 2×2 个输出而不是 1 个，shared memory 读取和全局访存都减半。256² 时反而略慢：
  64 个 block 填不满 58 个 SM。cuBLAS 在大矩阵上能到 12.2 TFLOP/s（上限就是这样测出来的），所以还差约 3 倍。
- **朴素 attention 变成了访存问题。** 它把完整的 N×N 分数矩阵（32 MB）写回显存，再读好几遍。用 running max 和 running sum
  一块一块做 softmax，分数就一直留在片上。用 cuBLAS 做两次 GEMM 的版本只比朴素版快 10%，因为慢的是 softmax 而不是 GEMM。
  另外还有一个 Triton 写的分块版本。

代码：[kernels](kernels)。

## 3. 一个训练步

在 IMDB 上微调 DistilBERT（6600 万参数），batch 32 × 256 token，AdamW，自己写的训练循环。

**它在 Roofline 上的位置。** 一步里 backward 59%、forward 32%、optimizer 8%、数据加载 0.7%（共 298 ms）。几乎所有计算都是
第 2 节里的大矩阵乘，只是现在每个权重被 8,192 个 token 共用。我估算每步约 2.2 TFLOP（6 × 非 embedding 参数 × token 数，
再加上 attention），也就是 7.4 TFLOP/s，约为 fp32 上限的 60%。另外两项证据一致：batch 翻倍步时几乎翻倍（batch 8 → 64：
88 → 553 ms），profiler 显示 GPU 98.6% 的时间在忙。

**所以手段是抬高上限。**

| 改动 | 步时 | 加速 |
| --- | --- | --- |
| fp32 | 299.6 ms | 1.00× |
| `torch.compile` | 292.5 ms | 1.02× |
| TF32 矩阵乘 | 164.8 ms | 1.82× |
| AMP（fp16 autocast + GradScaler） | 104.7 ms | 2.86× |

TF32 和 fp16 让矩阵乘跑在 tensor core 上，抬高了算力上限。`torch.compile` 主要省的是 launch 开销和小算子融合，而这个训练步
本来就不卡在那里，所以要约 395 步才能把 2.1 s 的编译时间赚回来。

**别让 GPU 饿着。** 只有一个数据加载进程时 GPU 要等每个 batch；改成两个 worker 后 epoch 从 2.88 s 降到 1.19 s，pinned memory
加 `non_blocking` 拷贝又把等待从 229 ms 降到 53 ms。显存方面，Adam 每个参数多 8 字节状态（这里 536 MB），SGD 没有。

![training](figures/training_step.png)

代码：[training](training)。

## 4. 推理

推理部分我从 DistilBERT 换成了 decoder-only 模型，因为生成需要因果 attention 和 KV cache。每一层还是由前面那三类算子组成，
profiler 也证实矩阵乘仍然是主要工作：在 14 亿模型上，prefill 和 decode 中矩阵乘都占 GPU kernel 时间的 90–97%。变的是共用每个
权重的 token 数。我用一个带 GQA 的 GPT 式 decoder，两个规模：1 亿和 14 亿参数（d_model 4096、8 层、32 个 query 头 / 8 个 KV 头），
因为这里只关心计时，所以用随机权重。

### 4.1 prefill 像训练，decode 不像

prefill 一次处理整个 prompt，和训练一样每个权重被很多 token 复用。decode 每步每条序列只生成一个 token，每个权重只被用
`batch` 次。

| 14 亿，prompt 128 | FLOP/B | 时间 | tokens/s |
| --- | --- | --- | --- |
| prefill，batch 32，bf16 | 4096 | 226 ms（算力上限的 73%） | 18,120 |
| decode，batch 1，fp32 | 0.5 | 22.9 ms（带宽上限的 99%） | 44 |
| decode，batch 1，bf16 | 1 | 12.2 ms | 82 |
| decode，batch 32，bf16 | 32 | 19.7 ms | 1,627 |

batch 1 时一步 decode 基本就是读一遍权重：实测 22.9 ms，按 250 GB/s 读 5.6 GB 需要 22.6 ms。算力再多也没用，有用的只有两件事：

- **少读字节。** bf16 把权重字节数减半，步时快 1.88×。再往 16 bit 以下走，见 4.4。
- **多复用。** batch 从 1 到 32，每步慢 1.6×，但每秒生成的 token 多 20×。

### 4.2 掉到上限以下

1 亿参数的模型在 bf16 下，batch 1、8、32 每步 decode 都是 3.3–3.6 ms，而读一遍权重只要 0.7 ms；bf16 也不比 fp32 快
（3.33 vs 3.07 ms）。profiler 显示每步约 106 个 kernel，GPU 只有 21% 的时间在忙。瓶颈是 CPU 发射小 kernel，也就是第 1 节测过
的那种开销。减少字节解决不了，CUDA Graphs 或 `torch.compile` 才行。

![decode](figures/decode.png)

### 4.3 KV cache

每条序列都要保存之前所有 token 的 key 和 value，所以显存和读写量随上下文增长。14 亿模型、batch 32 时，prompt 128 一步 decode
是 19.7 ms，prompt 512 是 39.8 ms。512 时 cache 在 bf16 下有 512 MiB，而简单的连续 cache 用 `torch.cat`，每一步都把整个 cache
复制一遍。

为了管理这部分显存，我实现了分页 KV cache 的核心部分：

- 带引用计数的块分配器；
- 分页 cache（vLLM 式 block table），在我的测试里（3 条 37 token 的序列）只需要 128 KiB，连续预留需要 192 KiB，实际占用只有 60 KiB；
- copy-on-write 前缀共享，占用从 80 KiB 降到 38 KiB（−52%）；
- 只在空闲块足够时才接纳请求的调度器。16-slot 的块每个请求平均浪费 7.3 个 slot，128-slot 的块浪费 62.3 个，
  因此吞吐高 19%、p99 延迟低 19%。

![kv cache](figures/kv_cache_memory.png)

### 4.4 降到 16 bit 以下

既然 decode 受权重字节数限制，bf16 之后的下一步就是每个权重用更少的 bit，前提是模型精度不能掉。衡量精度需要训练好的模型，
所以这部分用一个训练过的小 decoder（10 万参数，CPU），用和原模型输出的 KL 散度来衡量。

- **分组 int4：** 对称量化，每组一个 scale，一个字节打包两个 4 bit 值。在大小预算内 group size 16 的 KL 最低（0.0088）。
  加上 scale 每个权重 5 bit，decode 的带宽上限比 bf16 高 16 / 5 = 3.2×。
- **再往下：** 2 bit 时训练后量化会把模型搞坏（KL 1.82）；用 STE 做量化感知训练能拉回到 0.15。
- **剪枝作用小一些：** 剪掉 50% 权重的损失比 int4 大；CSR 稀疏矩阵乘要到 99% 稀疏度才比 dense 快，因为读下标和随机访存的
  开销超过了省下的计算。

代码：[inference](inference)（带测试；`bench_l4.py` 生成 4.1–4.3 的数据）。

## 5. 下次会先查什么

1. 在真实机器上测上限；fp32 GEMM 实际只到 datasheet 峰值的约 40%。
2. 优化前先算 FLOP/B。它决定该减少字节、增加复用，还是抬高算力上限。
3. 如果实测时间离两条上限都很远，就去 GPU 外面找原因：launch 开销、数据加载、同步。
4. 每次改动后都检查正确性。

## 局限性

- attention kernel 是单头、fp64 的学习版本，不是为了和 FlashAttention 比性能。Triton 和 PyTorch SDPA 的对比只测了一个小规模 fp32 的情况。
- int4 用的是 fake quantization（权重反量化回去），所以 3.2× 是带宽上限的理论值，不是实测的 int4 kernel。量化、剪枝、分页 cache
  和调度器都是在 CPU 上的小模型上跑的。
- L4 上的推理模型是随机权重，只用来计时；没有 CUDA Graphs 和 paged attention kernel，decode 会比 vLLM 这类真实引擎慢。
- kernel 的数字只测了一次；AMP 只测了速度和显存，没有检查精度。

## 代码与复现

```text
microbench/   测量基础：CPU 点积、kernel 发射开销、主机与设备之间的数据传输
kernels/      逐元素、GEMM、attention kernel（CUDA、cuBLAS、Triton）
training/     训练步工具函数 + train_bench.py
inference/    模型、量化、剪枝、KV cache、分页 cache、调度器、bench_l4.py
results/      L4 上的原始结果（JSON）
figures/      make_figures.py 和图
```

```bash
pip install -r requirements.txt
./run_gpu.sh                            # 复现本文所有 GPU 数字，RTX 4090 上约 40 分钟
cd inference && python -m pytest -q     # 量化、KV cache、调度器的 CPU 测试
cd figures && python make_figures.py
```

## 来源

这个项目来自哥大高性能机器学习课程（COMS 6998，2026 秋，Dr. Kaoutar El Maghraoui）的四次作业。我把结果按同一个负载重新组织，
把推理实验从 CPU 搬到了 L4，并加上了更大的模型、bf16 实验和 profiler 分析。仓库里不包含课程提供的文件（题目、autograder、host 端驱动）。
