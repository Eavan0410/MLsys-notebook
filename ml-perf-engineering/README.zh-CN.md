# 时间都去哪了：一个 transformer 在一张 GPU 上

[English](README.md) | **中文**

这个项目在一张 GPU 上跟踪同一个 transformer 负载：从一层里面的算子，到完整的训练 step，再到用真实 14B 模型做
LLM 推理。每一层我都问同一个问题：**它卡在算力、显存带宽，还是 GPU 以外的地方？** 所有结论都放在同一张我在这张卡上
实测的 roofline 上看，每个优化也都是根据这个答案来选的。

![roofline](figures/roofline.png)

**主要结论**

- DistilBERT 训练 step 跑到 fp32 算力上限的 57%，所以有用的手段是降精度（AMP 2.14×），而不是图编译
  （`torch.compile` 1.00×）。
- batch 1 的 LLM decode 受限于读权重：5.6B 模型每步 27.3 ms，而把权重读一遍就要 27.7 ms。只有减少字节
  （bf16：1.95×）或增加复用（batch 32：吞吐 22×）才能变快。
- 小模型离两条 roof 都很远，它的 decode step 主要时间花在 CPU 发射约 100 个 kernel 上。把整个 step 捕获成
  CUDA graph 后快了 3.8×。同样的方法在 Qwen3-14B 上是 1.10×，因为读 28 GB 权重已经占了大部分时间：模型越大，
  收益越小。我的 Qwen graph 版本达到读权重上限的 83%，SGLang 是 89%。
- 长上下文时，问题变成 KV cache 而不是权重；分页 cache 加前缀共享把它的显存减半。

## 1. 环境与测量方法

所有数字都来自同一台机器：1× RTX 4090（48 GB 版），驱动 595.80，CUDA 13.2，PyTorch 2.13，CPU 部分用
Intel Xeon Gold 6530。

**Roof。** 我用 8192 × 8192 的矩阵计时 `W @ X`，并逐步增加列数。只有一列时它只是在读 `W`，得到带宽；几千列时它
是算力受限。

| 数据类型 | 带宽 | 峰值算力 | ridge point |
| --- | --- | --- | --- |
| fp32（关闭 TF32） | 814 GB/s | 53.8 TFLOP/s | 66 FLOP/B |
| bf16 | 904 GB/s | 154.9 TFLOP/s | 171 FLOP/B |

每字节 FLOP 数低于 ridge point 的算子是带宽受限，高于它则是算力受限。

**规则。** 每个数字都是 warm-up 之后多次运行的中位数，原始结果里有 p10–p90 范围。这些规则来自很容易犯的错误：

- CUDA 调用会在 GPU 算完之前返回。不加同步测 DistilBERT 前向是 3.0 ms，真实时间是 22.6 ms。
- 第一次调用 cuBLAS 要加载 kernel 并选算法：第一次 94 ms，之后 4.4 ms。
- 每次 kernel 发射约 3 µs。每个元素发射一次 kernel 来加 10M 个数要 29.5 s，只发射一次是 0.15 ms。即使每次
  发射处理 256 个元素（1M 元素 14.7 ms），也比 CPU（2.4 ms）慢。
- 用统一内存（managed memory）时，第一次访问按需搬页：1 亿个元素要 112 ms，显式拷贝后只要 1.5 ms。
- 在 CPU 上道理一样：点积只有 0.25 FLOP/B，MKL（SIMD + 多线程）能到 50 GFLOP/s，而 Python 循环算 3 亿个元素
  要 68 s。
- 优化只有在输出仍然正确时才算数，所以这里每个 kernel 和模型改动都和参考实现对比过（最大误差、token 是否一致
  或测试）。

代码：[microbench](microbench)。

## 2. 一层里面的算子

transformer 的一层主要是三类算子：逐元素算子（加法、激活、归一化）、矩阵乘、attention。我把每一类都手写了一遍，
看它们落在 roof 的哪里。

| 算子 | FLOP/B | 优化前 | 优化后 | 改了什么 |
| --- | --- | --- | --- | --- |
| 逐元素（向量加） | 0.08 | 191 GB/s（roof 的 23%） | 741 GB/s（91%） | 合并访存，3.9× |
| 矩阵乘，4096² fp32 | ~683 | 7.1 TFLOP/s（13%） | 14.1 TFLOP/s（26%） | 2×2 寄存器分块，2.0× |
| Attention，N = 2048，fp64 | — | 4.24 ms | 1.53 ms | online softmax，不存 N×N 矩阵，2.8× |

- **逐元素算子是带宽受限，所以只有带宽重要。** 第一版里相邻线程读的地址相隔几千字节。把下标改成 `tid + j * T`
  后，一个 warp 一次事务就能读到 32 个相邻的 float。
- **矩阵乘在算力一侧，所以复用最重要。** 每个线程算一个 2×2 的块而不是一个值，每次乘加的 shared memory 读取
  和全局访存都减半。同样尺寸下 cuBLAS 是 50.6 TFLOP/s（roof 的 94%），我的 kernel 还差 3.6×：没有用
  tensor core，没有双缓冲，tile 大小也没调。在 256² 时我的 kernel 比 cuBLAS 快（3.3 vs 2.7 TFLOP/s），
  因为这个尺寸下固定开销比内层循环更重要。
- **朴素 attention 变成了访存问题。** 它把完整的 N×N 分数矩阵写出去再读好几遍。用 running max 和 running sum
  分块做 softmax，分数就一直留在片上。用 cuBLAS 做 GEMM 的版本并不比朴素版快（4.36 ms）：慢的是每行一个线程
  在 N×N 矩阵上做 softmax，而不是 GEMM。同样的分块思路用 Triton（fp32）写是 0.20 ms，这个小尺寸下 PyTorch
  SDPA 是 0.28 ms。

代码：[kernels](kernels)。

## 3. 一个训练 step

在 IMDB 上微调 DistilBERT（66M 参数），batch 32 × 256 token，AdamW，自己写的训练循环。

**它在 roof 上的位置。** 一个 step 里反向 58%，前向 31%，优化器 10%，数据加载 0.4%（共 73.4 ms）。几乎所有
FLOP 都来自第 2 节里那些大矩阵乘，只是现在每个权重对应 8,192 个 token。一个 step 是 2.23 TFLOP（6 × 线性层
权重 × token 数，再加 attention），所以 fp32 step 跑到 30.7 TFLOP/s，是 fp32 roof 的 57%。batch 测试也一致：
batch 放大 8 倍，时间是 5.2 倍（26.6 → 139.1 ms），说明 GPU 在做实事，而不是在等 kernel 发射。

**所以手段是抬高 roof。**

| 改动 | step 时间 | 加速 |
| --- | --- | --- |
| fp32 | 72.7 ms | 1.00× |
| `torch.compile` | 72.5 ms | 1.00× |
| TF32 矩阵乘 | 54.3 ms | 1.34× |
| AMP（fp16 autocast + GradScaler） | 34.0 ms | 2.14× |

TF32 和 fp16 让矩阵乘跑在 tensor core 上，抬高了算力 roof。AMP 还把峰值显存从 3.5 GB 降到 2.6 GB。
`torch.compile` 主要是去掉发射开销、融合小算子，而这个 step 本来就不卡在这些地方：编译 15 s 之后，每步几乎没省。

**让 GPU 吃饱。** 只用一个数据加载进程时，GPU 每个 epoch 要等 1.7 s。两个 worker 把它降到 0.19 s（epoch
6.3 → 4.8 s），再加 pinned memory 和 `non_blocking` 拷贝降到 0.06 s。显存方面，AdamW 每个参数存 8 字节状态
（这里 536 MB），SGD 不存。

![training](figures/training_step.png)

代码：[training](training)。

## 4. 推理

推理部分换成 decoder-only 模型，因为生成需要因果 attention 和 KV cache。我先用自己写的 GPT 风格 decoder
（分组查询注意力 GQA，随机权重），做了 101M 和 5.6B（d_model 8192，8 层）两个尺寸，方便干净地读 roofline。
然后用 Qwen3-14B 的真实权重验证结论。

### 4.1 Prefill 像训练，decode 不像

Prefill 一次处理整个 prompt，所以和训练一样，每个权重被很多 token 复用。Decode 每步每条序列只生成一个 token，
所以每个权重只被用 `batch` 次。

| 5.6B 模型，prompt 128 | FLOP/B | 时间 | token/s |
| --- | --- | --- | --- |
| prefill，batch 8，bf16 | 1024 | 77.1 ms（算力 roof 的 97%） | 13,288 |
| decode，batch 1，fp32 | 0.5 | 27.3 ms（读权重 27.7 ms） | 37 |
| decode，batch 1，bf16 | 1 | 14.0 ms（读权重 12.5 ms） | 71 |
| decode，batch 32，bf16 | 32 | 20.4 ms | 1,572 |

batch 1 时，一个 decode step 就是在读权重，多给算力也没用。有用的是两件事：

- **更少的字节。** bf16 让权重字节减半，step 时间降了 1.95×。4.5 节会继续降到 16 bit 以下。
- **更多的复用。** batch 1 → 32，每步慢 1.45×，但每秒 token 数多 22×。

### 4.2 当 CPU 成为瓶颈

101M 模型的 bf16 decode 在各个 batch 下都是每步约 2 ms，而读它的权重只要 0.22 ms，而且 bf16 不比 fp32 快。
profiler 显示每步约 106 个 kernel，GPU 只有 14% 的时间在忙。瓶颈是 CPU 发射小 kernel，也就是第 1 节测到的每次
约 3 µs，再加上 PyTorch 每个算子自己的开销。

**解决办法：把整个 decode step 捕获成一个 CUDA graph。** graph 把一个 step 的所有 kernel 录一次，之后 CPU 一次
发射就能重放。捕获要求形状固定，所以我写了一个 decode step：KV cache 预先分配（新的 key 和 value 用
`index_copy_` 写入），位置用 GPU 上的张量保存，attention 用 mask 覆盖所有 cache 槽位
（[static_decode.py](inference/static_decode.py)）。我测了三个版本，以便把 cache 布局的影响和 graph 的影响分开：

| bf16，prompt 128，每个 decode step 的 ms | eager（原始） | 静态 cache | 静态 cache + graph | 读权重 |
| --- | --- | --- | --- | --- |
| 101M，batch 1 | 1.51 | 1.18 | **0.40**（3.8×） | 0.22 |
| 101M，batch 32 | 1.70 | 1.30 | **0.51**（3.3×） | 0.22 |
| 5.6B，batch 1 | 14.03 | 13.90 | **13.70**（1.02×） | 12.47 |
| 5.6B，batch 32 | 20.27 | 16.70 | **16.48**（1.23×） | 12.47 |

所有情况下，graph 版本每一步的 top-1 token 都和原始模型一致，生成的 64 个 token 完全相同。小模型 batch 1 生成
64 个 token 从 681 提到 2,556 token/s。5.6B 模型本来就是带宽受限，graph 改变不大；它在 batch 32 的收益主要来自
静态 cache，省掉了每步用 `torch.cat` 拷贝整个 cache。

![decode](figures/decode.png)

### 4.3 同样的方法用在真实模型上：Qwen3-14B

我在 Qwen3-14B（bf16，真实权重，297 token 的 prompt，生成 64 个 token）上重复了这三个版本，用的是 Hugging Face
自己的模型和静态 cache，graph 用 `torch.cuda.CUDAGraph` 手动捕获（[bench_qwen.py](inference/bench_qwen.py)）。
一个 decode step 要读 14.0B 参数（28 GB），按实测带宽需要 30.9 ms。

| Qwen3-14B，每个 token 的 ms | batch 1 | batch 8 |
| --- | --- | --- |
| eager，动态 cache（HF 默认） | 40.9 | 42.7 |
| eager，静态 cache | 49.5 | 49.6 |
| 静态 cache + CUDA graph | **37.2** | **39.5** |
| SGLang 0.5.15，不开 CUDA graph | 35.3 | 37.6 |
| SGLang 0.5.15，开 CUDA graph | 34.7 | 36.8 |
| 读一遍权重 | 30.9 | 30.9 |

- graph 让静态 cache 的 step 快了 1.33×，达到读权重上限的 83%。和默认的动态 cache 相比是 1.10×，因为静态
  cache 会对所有预留槽位做 attention，自己也多出几百个 kernel。
- HF 默认的 step 要发射约 2,300 个 kernel（40 层，每层都有归一化、旋转位置编码和若干小算子）。这就是为什么
  Qwen 还能快 10%，而我的 5.6B 模型（每步约 200 个 kernel）只快 2%：发射开销取决于 kernel 数量，而不只是模型
  大小。
- top-1 token 和默认路径 100% 一致，生成的 64 个 token 完全相同。
- 作为参照，我用 SGLang 的 `bench_one_batch` 跑了同样的模型、prompt 长度和 batch。它在 batch 1 达到读权重上限
  的 89%，所以我的 graph 版本比生产级引擎慢 7%。它的 CUDA graph 只带来 1.02×，因为它的 eager 路径已经用了融合
  kernel（FlashInfer attention、融合的归一化和旋转位置编码），剩下的发射开销很少。这是从另一面说明同一件事：
  每步 kernel 越少，graph 的收益越小。

4.2 和 4.3 合起来说明 CUDA graph 什么时候值得用：小模型或 kernel 很多很碎时收益大，读权重占主导之后收益小。

### 4.4 KV cache

每条序列都要为过去的每个 token 保存 key 和 value，所以显存和访存随上下文增长。5.6B 模型 batch 32 时，
prompt 128 的 decode step 是 20.4 ms，prompt 512 是 32.0 ms。

为了管理这块显存，我实现了分页 KV cache 的核心部分，并在一个训练过的小 decoder 上验证：

- 带引用计数的 block 分配器；
- 分页 cache（vLLM 风格的 block table）。通过它生成的结果和不用 cache 时一致。在测试里（3 条序列 × 37 token），
  它需要 128 KiB 的池，连续预留则要 192 KiB，而实际只占用了其中 60 KiB；
- 写时复制（copy-on-write）的前缀共享：占用显存 80 → 38 KiB（−52%）；
- 只在空闲 block 足够时才接纳请求的调度器。用 16 槽位的 block 时，每个请求浪费 6.6 个槽位，128 槽位的 block
  则浪费 69.5 个，吞吐高 34%，p99 延迟低 27%。

![kv cache](figures/kv_cache_memory.png)

### 4.5 降到 16 bit 以下

既然 decode 受限于权重字节，bf16 之后的下一步就是每个权重用更少的 bit，前提是模型精度还在。验证精度需要一个
训练过的模型，所以这部分用一个训练过的小 decoder（102K 参数，CPU），用与原始输出的 KL 散度衡量。

- **分组 int4。** 对称量化，每组一个 scale，每字节打包两个 4 bit 编码。在 80 KB 预算下，group size 16 的 KL
  最低（0.0099）。算上 scale 是每权重 5 bit，所以 decode 的带宽上限比 bf16 高 16 / 5 = 3.2×。
- **再往下。** 2 bit 时训练后量化会把模型搞坏（KL 1.60）。用直通估计器（STE）做量化感知训练（QAT）能把它拉回到
  0.16。4 bit 时 QAT 降低了训练 loss，但 KL 反而升高（0.018 → 0.062）：它拟合的是数据，而不是原始模型的输出。
- **剪枝帮助更小。** 剪掉 50% 的权重比 int4 伤得更重（KL 0.32）。在这台 CPU 上，CSR 稀疏矩阵乘要在稀疏度
  50% 到 90% 之间才能赢过稠密，因为读索引和分散访存的代价比省下的 FLOP 还大。

代码：[inference](inference)（含测试）。本节的数字由 `bench_decode.py`、`bench_graphs.py`、`bench_qwen.py` 和
`bench_compression.py` 生成。

## 5. 下次我会先检查什么

1. 在实际机器上测 roof。这里 fp32 GEMM 的 roof（53.8 TFLOP/s）明显低于规格表峰值。
2. 优化之前先算每字节 FLOP 数。它告诉你该减字节、加复用，还是抬高算力 roof。
3. 如果实测时间离两条 roof 都很远，就去 GPU 外面找原因：发射开销、数据加载、同步。数一数每步有多少 kernel。
4. 每次改动之后都检查正确性。

## 局限

- attention kernel 是单头 fp64，是为了学习思路，不是为了和 FlashAttention 比。Triton vs SDPA 只是一个小尺寸
  fp32 的例子。
- int4 量化用的是伪量化（权重会被反量化），所以 3.2× 是带宽上限，不是实测的 int4 kernel。量化、剪枝、分页
  cache 和调度器都是在 CPU 上的小模型上跑的。
- 我自己的 decoder 是随机权重（只用于计时）。Qwen3-14B 用的是真实权重，但我的静态 cache 路径仍然对所有预留
  槽位做 attention，paged attention kernel 可以避免这一点。
- 这里用的 RTX 4090 是 48 GB 版，带宽和算力与标准 4090 相同。
- SGLang 的数字来自另一台同型号机器（SGLang 镜像，PyTorch 2.11），所以和我的数字之间的小差异可能部分来自硬件。

## 代码与复现

```text
microbench/   测量基础：CPU 点积、kernel 发射开销、主机-设备传输
kernels/      逐元素、GEMM 和 attention kernel（CUDA、cuBLAS、Triton）
training/     训练 step 工具函数 + train_bench.py
inference/    模型、静态 cache + CUDA graph、量化、剪枝、KV cache、调度器、benchmark
results/      这次运行的原始结果（JSON / JSON lines 和日志）
figures/      make_figures.py 和图
```

```bash
python3 -m pip install -r requirements.txt
./run_all.sh
(cd inference && python3 -m pytest -q)          # 量化、KV cache、静态 decode 的 CPU 测试
(cd figures && python3 make_figures.py)
```

两个脚本默认使用当前环境的 `python3` 和模型 ID `Qwen/Qwen3-14B`。用 `PYTHON` 可指定解释器。使用本地权重时，两次运行都可设置 `QWEN_MODEL=./models/Qwen3-14B`，相对路径以项目目录为准。若 MKL 安装在 Python 环境之外，可通过 `MKLROOT` 指定。

SGLang 参照不在 `run_all.sh` 里，因为它需要单独的环境：
`./inference/bench_sglang.sh` 会写出 `results/sglang.jsonl`。

已从发布的日志与模型元数据中移除机器特有的路径前缀。每个 benchmark 也会在结果旁边写一份日志（例如 `results/qwen_log.txt`）。

## 来源

这个项目来自 High Performance Machine Learning（COMS 6998，哥伦比亚大学，2026 秋季，Dr. Kaoutar El Maghraoui）
的四次作业。作业当时跑在 GCP L4 和 CPU 上。做这个仓库时，我把结果围绕同一个负载重新组织，把实验改写成独立的
benchmark，在一台 RTX 4090 上重跑了全部内容，并加上了更大的模型、CUDA graph 优化和 Qwen3-14B 验证。
