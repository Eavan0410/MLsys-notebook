# real model check: Qwen decode with real weights, the same three steps as bench_graphs.py
#   eager + dynamic cache (default HF path) -> eager + static cache -> static cache + CUDA graph
# the graph is captured by hand with torch.cuda.CUDAGraph (no torch.compile)
# python bench_qwen.py --model /path/to/Qwen3-14B --out ../results
# in mainland China: export HF_ENDPOINT=https://hf-mirror.com
import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

TEXT = ("The memory wall is the gap between how fast a processor can compute and how fast it can read "
        "data. During autoregressive decoding, each new token needs the full set of weights. ") * 8


def make_static_cache(model, batch, max_len):
    try:  # older transformers
        return StaticCache(config=model.config, max_batch_size=batch, max_cache_len=max_len,
                           device="cuda", dtype=torch.bfloat16)
    except TypeError:  # newer versions size the layers on first use
        return StaticCache(config=model.config, max_cache_len=max_len)


def set_cache_len(cache, n):
    # newer transformers write at each layer's own counter (cumulative_length) and only use
    # cache_position for the mask, so the counter must match the position we are decoding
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
    # greedy decode for n steps; with force, feed those tokens instead of our own argmax
    tok, toks = first, []
    for i in range(n):
        toks.append(step(tok, i)[:, -1:].argmax(-1))
        tok = toks[-1] if force is None else force[:, i:i + 1]
    return torch.cat(toks, 1)


def time_loop(fn, n, reps=3, setup=None):
    # median ms per decode step over reps runs of n steps (CUDA events)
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
    # kernels and GPU busy time of one decode step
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
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="HF name or local path")
    args = ap.parse_args()
    torch.manual_seed(0)
    n = args.new_tokens

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    n_params = sum(p.numel() for p in model.parameters())
    # a decode step reads every weight once, except the input embedding (one row per token).
    # if lm_head shares the embedding, it is read in full anyway.
    emb = model.get_input_embeddings().weight.numel()
    tied = getattr(model.config, "tie_word_embeddings", False)
    read_params = n_params if tied else n_params - emb
    res = {"model": args.model, "params": n_params, "params_read_per_step": read_params,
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

        # 1. eager, dynamic cache (what model.generate() uses by default)
        state = {}

        def reset_dynamic():
            state["cache"], state["first"] = prefill(model, ids)

        def dyn_step(t, i):
            out = model(input_ids=t, past_key_values=state["cache"], use_cache=True)
            state["cache"] = out.past_key_values  # older versions return a new cache object each step
            return out.logits

        reset_dynamic()
        run["eager_dynamic_profile"] = profile_step(dyn_step, state["first"])
        run["eager_dynamic_ms"], toks_dyn = time_loop(lambda: decode_loop(dyn_step, state["first"], n), n,
                                                      setup=reset_dynamic)
        first = state["first"]
        print(f"batch {batch}: eager dynamic {run['eager_dynamic_ms']:.2f} ms/token")

        try:
            # 2. eager, static cache (fixed shapes, position as a tensor)
            cache = make_static_cache(model, batch, P + n + 8)  # a few spare slots for warm-up calls
            prefill(model, ids, cache)

            def static_step(t, i):
                pos = torch.tensor([P + i], device="cuda")
                return model(input_ids=t, past_key_values=cache, cache_position=pos, use_cache=True).logits

            reset_static = lambda: set_cache_len(cache, P)
            run["eager_static_ms"], _ = time_loop(lambda: decode_loop(static_step, first, n), n, setup=reset_static)
            print(f"batch {batch}: eager static {run['eager_static_ms']:.2f} ms/token")

            # 3. the same static step captured once in a CUDA graph and replayed
            static_tok = first.clone()
            static_pos = torch.tensor([P], device="cuda")

            def capture_body():
                return model(input_ids=static_tok, past_key_values=cache, cache_position=static_pos,
                             use_cache=True).logits

            reset_static()  # the timing runs above left the counter at P + n
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):  # warm-up; the slots it writes are overwritten by the real steps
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
            # bf16 rounding differs between the paths: compare top-1 with the same inputs,
            # and report how long free-running generations stay identical
            forced = decode_loop(graph_step, first, n, force=toks_dyn)
            run["top1_agree_same_inputs"] = (forced == toks_dyn).float().mean().item()
            diff = (toks_dyn != toks_graph).any(0).nonzero()
            run["identical_prefix_tokens"] = int(diff[0]) if len(diff) else n
            print(f"batch {batch}: CUDA graph {run['graph_ms']:.2f} ms/token, "
                  f"top-1 agreement {run['top1_agree_same_inputs']:.0%}")
            del graph, cache
        except Exception as e:
            run["graph_error"] = f"{type(e).__name__}: {e}"[:500]
            print(f"batch {batch}: static/graph failed: {run['graph_error']}")

        res["runs"].append(run)
        print(json.dumps(run))
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "qwen.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'qwen.json'}")


if __name__ == "__main__":
    main()
