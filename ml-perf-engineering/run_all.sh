#!/bin/bash
# runs every benchmark, results go to results/ (about 1 h on an RTX 4090)
set -eo pipefail
export PYTHON="${PYTHON:-python3}"
cd "$(dirname "$0")"
mkdir -p results
make ARCH="${ARCH:-sm_89}"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv > results/gpu.txt

echo "== CPU: dot products and compression / KV cache experiments"
make cpu || echo "MKL not found, skipping dp3 (pip install mkl-devel)"
"$PYTHON" microbench/cpu_dot_product/run.py --build build --out results/dot_product.jsonl
"$PYTHON" inference/bench_compression.py --out results 2>&1 | tee results/compression_log.txt
(cd inference && "$PYTHON" -m pytest -q)

echo "== kernels"
./build/vecadd | tee results/vecadd.jsonl
./build/matmul | tee results/matmul.jsonl
./build/attention | tee results/attention.jsonl
"$PYTHON" kernels/attention/triton_attention.py | tee -a results/attention.jsonl

echo "== launch overhead and transfers"
./build/vecadd_cpu | tee results/launch.jsonl
./build/launch_transfer | tee -a results/launch.jsonl

echo "== training"
"$PYTHON" training/train_bench.py --out results 2>&1 | tee results/train_log.txt

echo "== inference: roofline, prefill vs decode"
"$PYTHON" inference/bench_decode.py --out results 2>&1 | tee results/decode_log.txt

echo "== inference: CUDA graphs"
"$PYTHON" inference/bench_graphs.py --out results 2>&1 | tee results/graphs_log.txt

echo "== inference: Qwen3-14B"
"$PYTHON" inference/bench_qwen.py --out results --model "${QWEN_MODEL:-Qwen/Qwen3-14B}" 2>&1 | tee results/qwen_log.txt

echo "done, see results/"
