# LLM prefill vs decode on the L4

HW4 measured prefill and decode on a CPU. This experiment repeats it on an NVIDIA L4 so that every
part of the project uses the same GPU, and adds a larger model and bf16.

- `model_gpu.py`: TinyGPT from HW4 with three small changes so it runs on a GPU
- `run_l4.py`: correctness check, roofline calibration, prefill/decode timing, profiler summary
- `results/`: `l4_results.json` and the full console log from the L4 run

```bash
conda activate hw            # torch 2.9.0+cu128
python run_l4.py             # full run, writes results/l4_results.json
python run_l4.py --smoke     # quick test, also works on CPU
```
