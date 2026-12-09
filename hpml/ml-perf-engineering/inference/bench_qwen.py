# real model check: Qwen2.5 decode, eager (dynamic cache) vs static cache + CUDA graphs
# (torch.compile mode="reduce-overhead"). The 7B model is ~15 GB in bf16 and downloads once.
# in mainland China: export HF_ENDPOINT=https://hf-mirror.com
import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

TEXT = ("The memory wall is the gap between how fast a processor can compute and how fast it can read "
        "data. During autoregressive decoding, each new token needs the full set of weights. ") * 8


class StepTimer(StoppingCriteria):
    # called once per generated token; generate() syncs with the GPU every step,
    # so the gaps between calls are the per-step decode times
    def __init__(self):
        self.t = []

    def __call__(self, input_ids, scores, **kwargs):
        self.t.append(time.perf_counter())
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def per_token_ms(model, inputs, n_new, reps=3):
    # median step time over the decode steps (the first gap includes the prefill and is dropped)
    meds, out = [], None
    for _ in range(reps):
        timer = StepTimer()
        out = model.generate(**inputs, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([timer]))
        gaps = sorted((b - a) * 1e3 for a, b in zip(timer.t[1:], timer.t[2:]))
        meds.append(gaps[len(gaps) // 2])
    return sorted(meds)[reps // 2], out


def profile_decode_step(model, inputs):
    # one eager decode step after a prefill: number of kernels and GPU busy time
    with torch.no_grad():
        out = model(**inputs, use_cache=True)
        pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        model(input_ids=nxt, past_key_values=pkv, use_cache=True)  # warm-up
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t = time.perf_counter()
            model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t) * 1e3
    kernels = [e for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CUDA")
               and e.device_time_total > 0]
    kernel_ms = sum(e.device_time_total for e in kernels) / 1e3
    return {"n_kernels": len(kernels), "kernel_ms": kernel_ms, "wall_ms": wall, "gpu_busy": kernel_ms / wall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="HF name or local path")
    args = ap.parse_args()
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    orig_forward = model.forward
    if hasattr(model.generation_config, "disable_compile"):
        model.generation_config.disable_compile = True  # newer transformers compile static caches on their own
    n_params = sum(p.numel() for p in model.parameters())
    # a decode step reads every weight once, except the input embedding (one row per token).
    # if lm_head shares the embedding, it is read in full anyway.
    emb = model.get_input_embeddings().weight.numel()
    tied = getattr(model.config, "tie_word_embeddings", False)
    read_params = n_params if tied else n_params - emb
    res = {"model": args.model, "params": n_params, "params_read_per_step": read_params,
           "weight_gb": read_params * 2 / 1e9, "runs": []}

    l4 = Path(args.out) / "decode_results.json"
    if l4.exists():
        bw = json.loads(l4.read_text())["calibration"]["bf16"]["bandwidth"]
        res["weight_read_ms"] = read_params * 2 / bw * 1e3
        print(f"{n_params / 1e9:.2f}B params, reading the weights once takes {res['weight_read_ms']:.1f} ms")

    for batch in [1, 8]:
        inputs = tok([TEXT] * batch, return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

        # eager: dynamic cache, one python call per layer op
        model.generation_config.cache_implementation = None
        model.forward = orig_forward
        prof = profile_decode_step(model, inputs)
        eager_ms, eager_out = per_token_ms(model, inputs, args.new_tokens)
        run = {"batch": batch, "prompt_len": prompt_len, "eager_ms_per_token": eager_ms, "eager_profile": prof}

        # static cache + CUDA graphs through torch.compile
        try:
            model.generation_config.cache_implementation = "static"
            compiled = torch.compile(orig_forward, mode="reduce-overhead", fullgraph=True)

            def graphed_forward(*a, **k):
                # each replay writes its outputs into the same memory, but generate() still reads the
                # previous step's logits afterwards, so start a new graph step and keep a copy of them
                torch.compiler.cudagraph_mark_step_begin()
                out = compiled(*a, **k)
                out.logits = out.logits.clone()
                return out

            model.forward = graphed_forward
            t = time.perf_counter()
            for _ in range(3):  # compile + capture
                model.generate(**inputs, max_new_tokens=args.new_tokens, min_new_tokens=args.new_tokens,
                               do_sample=False)
            torch.cuda.synchronize()
            run["compile_s"] = time.perf_counter() - t
            graph_ms, graph_out = per_token_ms(model, inputs, args.new_tokens)
            new = slice(prompt_len, None)
            run["graph_ms_per_token"] = graph_ms
            # bf16 rounding differs between the two paths; report how many leading tokens are identical
            diff = (eager_out[:, new] != graph_out[:, new]).any(0).nonzero()
            run["identical_prefix_tokens"] = int(diff[0]) if len(diff) else args.new_tokens
        except Exception as e:
            run["graph_error"] = f"{type(e).__name__}: {e}"[:500]
        finally:
            model.forward = orig_forward
            model.generation_config.cache_implementation = None

        res["runs"].append(run)
        print(json.dumps(run))
        torch._dynamo.reset()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "qwen.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'qwen.json'}")


if __name__ == "__main__":
    main()
