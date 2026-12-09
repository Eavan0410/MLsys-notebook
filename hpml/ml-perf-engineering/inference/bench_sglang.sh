#!/bin/bash
# the same model in SGLang, as the production reference for bench_qwen.py:
# same batch sizes, prompt length and 64 output tokens, with and without SGLang's CUDA graphs.
# run it in its own environment so SGLang's torch does not replace the one used for everything else:
#   python -m venv ~/sgl && source ~/sgl/bin/activate && pip install "sglang[all]"
set -e
cd "$(dirname "$0")/.."
mkdir -p results
MODEL=${QWEN_MODEL:-Qwen/Qwen2.5-7B-Instruct}
# use the prompt length that bench_qwen.py measured, so the numbers line up
IN=${INPUT_LEN:-$(python -c "import json; print(json.load(open('results/qwen.json'))['runs'][0]['prompt_len'])" 2>/dev/null || echo 297)}
echo "model $MODEL, input length $IN"
rm -f results/sglang.jsonl

python -m sglang.bench_one_batch --model-path "$MODEL" --batch-size 1 8 --input-len "$IN" --output-len 64 \
    --run-name cuda_graph --result-filename results/sglang.jsonl
python -m sglang.bench_one_batch --model-path "$MODEL" --batch-size 1 8 --input-len "$IN" --output-len 64 \
    --disable-cuda-graph --run-name no_cuda_graph --result-filename results/sglang.jsonl

pip list 2>/dev/null | grep -iE "^(sglang|torch|flashinfer)" > results/sglang_versions.txt
echo "wrote results/sglang.jsonl"
