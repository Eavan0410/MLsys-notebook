# DistilBERT fine-tuning step on IMDB: where the time goes and what makes it faster
# python train_bench.py          full run on a GPU (~5 min on an RTX 4090, downloads model + IMDB once)
# python train_bench.py --smoke  tiny random model and fake data, works on cpu
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn

from train_perf import (count_graph_breaks, fn_fixed, fn_with_break, loader, make_collate_fn,
                        mixed_precision_step, time_training_step, tokenize_function, train_one_step)


def summarize(xs):
    xs = sorted(xs)
    n = len(xs)
    return {"median": xs[n // 2], "p10": xs[int(0.1 * (n - 1))], "p90": xs[round(0.9 * (n - 1))], "n": n}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_steps(step_fn, device, warmup, iters):
    for _ in range(warmup):
        step_fn()
    ts = []
    for _ in range(iters):
        sync(device)
        t = time.perf_counter()
        step_fn()
        sync(device)
        ts.append((time.perf_counter() - t) * 1e3)
    return summarize(ts)


def step_flops(model, batch):
    # 6 * (weights in linear layers) * tokens, plus attention scores and P @ V (x3 for backward)
    tokens = batch["input_ids"].numel()
    B, T = batch["input_ids"].shape
    linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    cfg = model.config
    attn = 3 * cfg.n_layers * 4 * B * T * T * cfg.dim
    return 6 * linear * tokens + attn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    if args.smoke:
        from transformers import DistilBertConfig, DistilBertForSequenceClassification

        class FakeTok:
            pad_token_id = 0

            def __call__(self, text, truncation=True, max_length=256):
                return {"input_ids": [hash(w) % 999 + 1 for w in text.split()][:max_length]}

        tokenizer = FakeTok()
        rows = [{"text": " ".join(["word"] * (20 + i % 30)), "label": i % 2} for i in range(64)]
        cfg = DistilBertConfig(vocab_size=1000, dim=32, hidden_dim=64, n_layers=2, n_heads=4)
        new_model = lambda: DistilBertForSequenceClassification(cfg).to(device)
        warm, iters, bs = 1, 3, 8
    else:
        assert device.type == "cuda", "use --smoke without a GPU"
        from datasets import load_dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        imdb = load_dataset("stanfordnlp/imdb")["train"].shuffle(seed=0).select(range(2000))  # train split is sorted by label
        rows = [{"text": t, "label": l} for t, l in zip(imdb["text"], imdb["label"])]
        new_model = lambda: AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", num_labels=2).to(device)
        warm, iters, bs = 5, 20, 32

    collate = make_collate_fn(tokenizer)
    batch_of = lambda n: collate([{"input_ids": tokenize_function(r["text"], tokenizer), "label": r["label"]}
                                  for r in (rows * 4)[:n]])
    fixed = batch_of(bs)
    torch.set_float32_matmul_precision("highest")  # plain fp32 unless stated
    res = {"environment": {"python": platform.python_version(), "torch": torch.__version__,
                           "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"},
           "batch_shape": list(fixed["input_ids"].shape)}

    # 1. per-phase breakdown over one pass of the data
    print("[1] phase breakdown")
    model = new_model()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    per_step = []
    it = iter(loader(rows, tokenizer, batch_size=bs, num_workers=0 if args.smoke else 2))
    while True:
        t = time.perf_counter()
        try:
            b = next(it)
        except StopIteration:
            break
        wait = time.perf_counter() - t
        r = time_training_step(model, b, opt, device)
        r["data"] += wait
        r["total"] += wait
        per_step.append(r)
    keep = per_step[warm:]
    res["phases_ms"] = {k: summarize([r[k] * 1e3 for r in keep]) for k in per_step[0]}
    print({k: round(v["median"], 2) for k, v in res["phases_ms"].items()})

    # timing without a sync only measures the launches
    b = {k: v.to(device) for k, v in fixed.items()}
    nosync, withsync = [], []
    for _ in range(10):
        sync(device)
        t = time.perf_counter()
        with torch.no_grad():
            model(**b)
        nosync.append((time.perf_counter() - t) * 1e3)
        sync(device)
        withsync.append((time.perf_counter() - t) * 1e3)
    res["forward_nosync_ms"], res["forward_sync_ms"] = summarize(nosync), summarize(withsync)
    print(f"forward without sync {res['forward_nosync_ms']['median']:.2f} ms, with sync {res['forward_sync_ms']['median']:.2f} ms")

    # 2. batch scaling: grows with batch -> compute bound, flat -> launch bound
    print("[2] batch scaling")
    res["batch_scaling_ms"] = {}
    for n in ([2, 4, 8] if args.smoke else [8, 16, 32, 64]):
        bb = batch_of(n)
        res["batch_scaling_ms"][n] = time_steps(lambda: train_one_step(model, bb, opt, device), device, 3, 10)
        print(n, round(res["batch_scaling_ms"][n]["median"], 2))
    del model, opt

    # 3. precision
    print("[3] precision")
    res["precision"] = {}
    for name in ["fp32", "tf32", "amp_fp16"]:
        model = new_model()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
        torch.set_float32_matmul_precision("high" if name == "tf32" else "highest")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        if name == "amp_fp16":
            scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
            s = time_steps(lambda: mixed_precision_step(model, fixed, opt, device, scaler), device, warm, iters)
        else:
            s = time_steps(lambda: train_one_step(model, fixed, opt, device), device, warm, iters)
        if device.type == "cuda":
            s["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
        res["precision"][name] = s
        print(name, round(s["median"], 2))
        if name == "fp32":
            flops = step_flops(model, fixed)
            res["step_tflop"] = flops / 1e12
            res["fp32_achieved_tflops"] = flops / (s["median"] / 1e3) / 1e12
            print(f"~{res['step_tflop']:.2f} TFLOP per step, {res['fp32_achieved_tflops']:.2f} TFLOP/s in fp32")
        del model, opt
    torch.set_float32_matmul_precision("highest")

    # 4. torch.compile
    print("[4] compile")
    res["graph_breaks"] = {"python_if": count_graph_breaks(fn_with_break, torch.randn(16)),
                           "torch_where": count_graph_breaks(fn_fixed, torch.randn(16))}
    model = new_model()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    eager = time_steps(lambda: train_one_step(model, fixed, opt, device), device, warm, iters)
    cmodel = torch.compile(model)
    sync(device)
    t = time.perf_counter()
    train_one_step(cmodel, fixed, opt, device)
    sync(device)
    compile_s = time.perf_counter() - t
    comp = time_steps(lambda: train_one_step(cmodel, fixed, opt, device), device, warm, iters)
    saved = (eager["median"] - comp["median"]) / 1e3
    res["compile"] = {"eager_ms": eager, "compiled_ms": comp, "compile_s": compile_s,
                      "break_even_steps": compile_s / saved if saved > 0 else None}
    print(f"eager {eager['median']:.2f} ms, compiled {comp['median']:.2f} ms, compile {compile_s:.1f} s")
    del model, opt, cmodel

    # 5. input pipeline: one pass over the data per setting
    print("[5] data loading")
    res["data_loading"] = {}
    model = new_model()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    settings = [(0, False)] if args.smoke else [(0, False), (2, False), (2, True)]
    for nw, pin in settings:
        sync(device)
        wait, t0 = 0.0, time.perf_counter()
        it = iter(loader(rows, tokenizer, batch_size=bs, num_workers=nw, pin_memory=pin and device.type == "cuda"))
        while True:
            t = time.perf_counter()
            try:
                b = next(it)
            except StopIteration:
                break
            b = {k: v.to(device, non_blocking=pin) for k, v in b.items()}
            wait += time.perf_counter() - t
            train_one_step(model, b, opt, device)
        sync(device)
        key = f"workers={nw},pin={pin}"
        res["data_loading"][key] = {"epoch_s": time.perf_counter() - t0, "data_wait_s": wait}
        print(key, {k: round(v, 3) for k, v in res["data_loading"][key].items()})
    del model, opt

    # 6. optimizer state memory
    res["optimizer_state_mb"] = {}
    for name, cls in [("sgd", torch.optim.SGD), ("adamw", torch.optim.AdamW)]:
        model = new_model()
        opt = cls(model.parameters(), lr=1e-3)
        train_one_step(model, fixed, opt, device)
        state = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values()
                    if torch.is_tensor(v) and v.dim() > 0)
        res["optimizer_state_mb"][name] = state / 1e6
        del model, opt
    print("optimizer state MB", res["optimizer_state_mb"])

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    name = "train_smoke.json" if args.smoke else "train_results.json"
    (out / name).write_text(json.dumps(res, indent=1))
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
