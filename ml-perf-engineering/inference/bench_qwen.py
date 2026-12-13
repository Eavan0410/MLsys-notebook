# Qwen3-14B decode: eager (dynamic cache) vs static cache vs static cache + CUDA graph
# python3 bench_qwen.py --out ../results
import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

TEXT = ("The memory wall is the gap between how fast a processor can compute and how fast it can read "
        "data. During autoregressive decoding, each new token needs the full set of weights. ") * 8


def set_cache_len(cache, n):
    # transformers 5 writes at each layer's own counter, not at cache_position
    for layer in getattr(cache, "layers", []):
        if torch.is_tensor(getattr(layer, "cumulative_length", None)):
            layer.cumulative_length.fill_(n)


@torch.no_grad()
def prefill(model, ids, cache=None):
    kw = {"cache_position": torch.arange(ids.shape[1], device=ids.device)} if cache is not None else {}
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, **kw)
    return out.past_key_values, out.logits[:, -1:].argmax(-1)


@torch.no_grad()
def decode_loop(step, first, n, force=None):
    tok, toks = first, []
    for i in range(n):
        toks.append(step(tok, i)[:, -1:].argmax(-1))
        tok = toks[-1] if force is None else force[:, i:i + 1]
    return torch.cat(toks, 1)


def time_loop(fn, n, reps=3, setup=None):
    ms = []
    out = None
    for _ in range(reps):
        if setup:
            setup()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        ms.append(start.elapsed_time(end) / n)
    return sorted(ms)[reps // 2], out


def profile_step(step, first):
    with torch.no_grad():
        step(first, 0)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t = time.perf_counter()
            step(first, 0)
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
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    args = ap.parse_args()
    torch.manual_seed(0)
    n = args.new_tokens

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    n_params = sum(p.numel() for p in model.parameters())
    # every weight is read once per step, except the input embedding
    emb = model.get_input_embeddings().weight.numel()
    tied = getattr(model.config, "tie_word_embeddings", False)
    read_params = n_params if tied else n_params - emb
    model_id = Path(args.model).resolve().name if Path(args.model).is_dir() else args.model
    res = {"model": model_id, "params": n_params, "params_read_per_step": read_params,
           "weight_gb": read_params * 2 / 1e9, "runs": []}
    dec = Path(args.out) / "decode_results.json"
    if dec.exists():
        bw = json.loads(dec.read_text())["calibration"]["bf16"]["bandwidth"]
        res["weight_read_ms"] = read_params * 2 / bw * 1e3
        print(f"{n_params / 1e9:.2f}B params, reading the weights once takes {res['weight_read_ms']:.1f} ms")

    for batch in [1, 8]:
        ids = tok([TEXT] * batch, return_tensors="pt")["input_ids"].cuda()
        P = ids.shape[1]
        run = {"batch": batch, "prompt_len": P, "new_tokens": n}

        # 1. default HF path
        state = {}

        def reset_dynamic():
            state["cache"], state["first"] = prefill(model, ids)

        def dyn_step(t, i):
            out = model(input_ids=t, past_key_values=state["cache"], use_cache=True)
            state["cache"] = out.past_key_values
            return out.logits

        reset_dynamic()
        run["eager_dynamic_profile"] = profile_step(dyn_step, state["first"])
        run["eager_dynamic_ms"], toks_dyn = time_loop(lambda: decode_loop(dyn_step, state["first"], n), n,
                                                      setup=reset_dynamic)
        first = state["first"]
        print(f"batch {batch}: eager dynamic {run['eager_dynamic_ms']:.2f} ms/token")

        # 2. static cache, fixed shapes
        cache = StaticCache(config=model.config, max_cache_len=P + n + 8)
        prefill(model, ids, cache)

        def static_step(t, i):
            pos = torch.tensor([P + i], device="cuda")
            return model(input_ids=t, past_key_values=cache, cache_position=pos, use_cache=True).logits

        reset_static = lambda: set_cache_len(cache, P)
        run["eager_static_ms"], _ = time_loop(lambda: decode_loop(static_step, first, n), n, setup=reset_static)
        print(f"batch {batch}: eager static {run['eager_static_ms']:.2f} ms/token")

        # 3. same step, captured once and replayed
        static_tok = first.clone()
        static_pos = torch.tensor([P], device="cuda")

        def capture_body():
            return model(input_ids=static_tok, past_key_values=cache, cache_position=static_pos,
                         use_cache=True).logits

        reset_static()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                capture_body()
        torch.cuda.current_stream().wait_stream(s)
        reset_static()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            static_logits = capture_body()

        def graph_step(t, i):
            static_tok.copy_(t)
            static_pos.fill_(P + i)
            graph.replay()
            return static_logits

        run["graph_ms"], toks_graph = time_loop(lambda: decode_loop(graph_step, first, n), n, setup=reset_static)
        reset_static()
        run["graph_profile"] = profile_step(graph_step, first)
        reset_static()
        # bf16 rounding differs a bit, so compare top-1 on the same inputs
        forced = decode_loop(graph_step, first, n, force=toks_dyn)
        run["top1_agree_same_inputs"] = (forced == toks_dyn).float().mean().item()
        diff = (toks_dyn != toks_graph).any(0).nonzero()
        run["identical_prefix_tokens"] = int(diff[0]) if len(diff) else n
        print(f"batch {batch}: CUDA graph {run['graph_ms']:.2f} ms/token, "
              f"top-1 agreement {run['top1_agree_same_inputs']:.0%}")
        del graph, cache
        res["runs"].append(run)
        print(json.dumps(run))
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "qwen.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'qwen.json'}")


if __name__ == "__main__":
    main()
