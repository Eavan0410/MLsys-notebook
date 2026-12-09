#!/bin/bash
# builds and runs every GPU benchmark, results go to results/
#   ./run_gpu.sh                    kernels, microbenchmarks, training (~10 min on an L4)
#   ./run_gpu.sh --with-inference   also the LLM prefill/decode benchmark (~10 min more)
set -e
cd "$(dirname "$0")"
mkdir -p results
make ARCH=${ARCH:-sm_89}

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

if [ "$1" == "--with-inference" ]; then
    echo "== inference"
    python inference/bench_l4.py --out results 2>&1 | tee results/results_log.txt
fi

nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv > results/gpu.txt
echo "done, see results/"
