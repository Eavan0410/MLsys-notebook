# decode step: original eager vs static cache vs static cache + CUDA graph
# python bench_graphs.py          full run on a GPU (~3 min)
# python bench_graphs.py --smoke  tiny model on cpu, no graph (checks the code only)
import argparse
import json
from pathlib import Path

import torch

from bench_decode import MODELS, VOCAB, build, linear_weight_count, sync, time_fn
from kv_cache import ContiguousKVCache
from static_decode import GraphedDecode, StaticKVCache, decode_step


def copy_cache(c):
    out = ContiguousKVCache()
    out.k, out.v = dict(c.k), dict(c.v)
    return out


def time_loop(fn, device, n_tokens):
    # whole generation loop, CUDA events on GPU
    if device.type == "cuda":
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        sync(device)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end), out
    import time
    t = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t) * 1e3, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = device.type == "cuda"

    if args.smoke:
        models = {"small": dict(d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, max_len=256)}
        batches, P, n_gen, warmup, repeats = [1, 4], 16, 8, 1, 3
        dtype = torch.float32
    else:
        assert use_graph, "the full run needs a GPU"
        models = MODELS
        batches, P, n_gen, warmup, repeats = [1, 8, 32], 128, 64, 3, 20
        dtype = torch.bfloat16
    max_len = P + n_gen

    bw = None
    l4 = Path(args.out) / "decode_results.json"
    if l4.exists():
        bw = json.loads(l4.read_text())["calibration"]["bf16"]["bandwidth"]

    rows = []
    print(f"{'model':>6} {'batch':>5} {'eager ms':>9} {'static ms':>10} {'graph ms':>9} {'weights ms':>10} "
          f"{'gen eager tok/s':>15} {'gen graph tok/s':>15} {'max err':>8} {'top1 agree':>11}")
    for mname, cfg in models.items():
        model = build(cfg, device, dtype)
        weight_ms = linear_weight_count(model) * torch.finfo(dtype).bits / 8 / bw * 1e3 if bw else None
        for b in batches:
            prompts = torch.randint(0, VOCAB, (b, P), generator=torch.Generator().manual_seed(0)).to(device)
            with torch.no_grad():
                prefilled = ContiguousKVCache()
                nxt = model(prompts, prefilled)[:, -1:].argmax(-1)
            state = {}

            def reset():
                state["c"] = copy_cache(prefilled)

            def eager_step():
                with torch.no_grad():
                    return model(nxt, state["c"], pos_offset=P)

            t_eager = time_fn(eager_step, device, warmup, repeats, setup=reset)

            static = StaticKVCache(model, b, max_len, device, dtype)
            static.load(prefilled)
            pos = torch.tensor([P], device=device)
            slots = torch.arange(max_len, device=device)

            def static_step():
                with torch.no_grad():
                    return decode_step(model, nxt, static, pos, slots)

            t_static = time_fn(static_step, device, warmup, repeats)

            # correctness of one step against the original model
            reset()
            ref = eager_step()
            graph = GraphedDecode(model, static, b) if use_graph else None
            out = graph(nxt, P) if use_graph else static_step()
            max_err = (out.float() - ref.float()).abs().max().item()
            t_graph = time_fn(lambda: graph(nxt, P), device, warmup, repeats) if use_graph else None

            # generate n_gen tokens greedily both ways and compare tokens/s and the tokens themselves
            def gen_eager():
                c, tok, toks = copy_cache(prefilled), nxt, []
                with torch.no_grad():
                    for i in range(n_gen):
                        tok = model(tok, c, pos_offset=P + i)[:, -1:].argmax(-1)
                        toks.append(tok)
                return torch.cat(toks, 1)

            def gen_graph(force=None):
                # force: feed these tokens instead of our own argmax (same inputs as eager)
                static.load(prefilled)
                tok, toks = nxt, []
                with torch.no_grad():
                    for i in range(n_gen):
                        logits = graph(tok, P + i) if use_graph else decode_step(
                            model, tok, static, torch.tensor([P + i], device=device), slots)
                        toks.append(logits[:, -1:].argmax(-1))
                        tok = toks[-1] if force is None else force[:, i:i + 1]
                return torch.cat(toks, 1)

            gen_eager()
            gen_graph()  # warm-up
            ms_e, toks_e = time_loop(gen_eager, device, n_gen)
            ms_g, toks_g = time_loop(gen_graph, device, n_gen)
            # bf16 rounding differs between the two paths, so free-running generations can split after
            # a near tie. Compare top-1 with identical inputs, and report how long they stay identical.
            same = (gen_graph(force=toks_e) == toks_e).float().mean().item()
            diff = (toks_e != toks_g).any(0).nonzero()
            prefix = int(diff[0]) if len(diff) else n_gen

            row = {"model": mname, "batch": b, "prompt": P, "dtype": str(dtype).split(".")[-1],
                   "eager_s": t_eager, "static_s": t_static, "graph_s": t_graph, "weight_read_ms": weight_ms,
                   "gen_tokens": n_gen, "gen_eager_tok_s": b * n_gen / (ms_e / 1e3),
                   "gen_graph_tok_s": b * n_gen / (ms_g / 1e3), "max_abs_err": max_err, "top1_agree_same_inputs": same,
                   "identical_prefix_tokens": prefix}
            rows.append(row)
            g = f"{t_graph['median'] * 1e3:9.2f}" if t_graph else f"{'-':>9}"
            w = f"{weight_ms:10.2f}" if weight_ms else f"{'-':>10}"
            print(f"{mname:>6} {b:>5} {t_eager['median'] * 1e3:9.2f} {t_static['median'] * 1e3:10.2f} {g} {w} "
                  f"{row['gen_eager_tok_s']:15,.0f} {row['gen_graph_tok_s']:15,.0f} {max_err:8.1e} {same:11.0%}")
            del static, graph
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    name = "graphs_smoke.json" if args.smoke else "graphs.json"
    (out / name).write_text(json.dumps(rows, indent=1))
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
