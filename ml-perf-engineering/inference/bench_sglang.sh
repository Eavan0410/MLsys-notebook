#!/bin/bash
# SGLang reference for bench_qwen.py (run in a separate env with sglang installed)
set -e
PYTHON="${PYTHON:-python3}"
cd "$(dirname "$0")/.."
mkdir -p results
MODEL=${QWEN_MODEL:-Qwen/Qwen3-14B}
IN=${INPUT_LEN:-$("$PYTHON" -c "import json; print(json.load(open('results/qwen.json'))['runs'][0]['prompt_len'])" 2>/dev/null || echo 297)}
label=$MODEL
if [[ -d "$MODEL" ]]; then label=$(basename "$MODEL"); fi
echo "model $label, input length $IN"
rm -f results/sglang.jsonl

"$PYTHON" -m sglang.bench_one_batch --model-path "$MODEL" --batch-size 1 8 --input-len "$IN" --output-len 64 \
    --run-name cuda_graph --result-filename results/sglang.jsonl
"$PYTHON" -m sglang.bench_one_batch --model-path "$MODEL" --batch-size 1 8 --input-len "$IN" --output-len 64 \
    --disable-cuda-graph --run-name no_cuda_graph --result-filename results/sglang.jsonl

"$PYTHON" -m pip list 2>/dev/null | grep -iE "^(sglang|torch|flashinfer)" > results/sglang_versions.txt
echo "wrote results/sglang.jsonl"
