#!/bin/bash
# builds and runs every benchmark in this project on one machine, results go to results/
# about 45 min on an RTX 4090 machine (CPU parts run on the same machine's CPU)
# in mainland China set HF_ENDPOINT=https://hf-mirror.com first (DistilBERT, IMDB, Qwen2.5-7B are downloaded once)
set -e
cd "$(dirname "$0")"
mkdir -p results
make ARCH=${ARCH:-sm_89}
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv > results/gpu.txt

echo "== CPU: dot products and compression / KV cache experiments"
make cpu || echo "MKL not found, skipping dp3 (pip install mkl-devel)"
python microbench/cpu_dot_product/run.py --build build --out results/dot_product.jsonl
python inference/bench_compression.py --out results 2>&1 | tee results/compression_log.txt
(cd inference && python -m pytest -q)

echo "== kernels"
./build/vecadd | tee results/vecadd.jsonl
./build/matmul | tee results/matmul.jsonl
./build/attention | tee results/attention.jsonl
python kernels/attention/triton_attention.py | tee -a results/attention.jsonl

echo "== launch overhead and transfers"
./build/vecadd_cpu | tee results/launch.jsonl
./build/launch_transfer | tee -a results/launch.jsonl

echo "== training"
python training/train_bench.py --out results 2>&1 | tee results/train_log.txt

echo "== inference: roofline, prefill vs decode"
python inference/bench_decode.py --out results 2>&1 | tee results/decode_log.txt

echo "== inference: CUDA graphs"
python inference/bench_graphs.py --out results 2>&1 | tee results/graphs_log.txt

echo "== inference: Qwen2.5-7B"
python inference/bench_qwen.py --out results ${QWEN_MODEL:+--model $QWEN_MODEL} 2>&1 | tee results/qwen_log.txt

echo "done, see results/"
