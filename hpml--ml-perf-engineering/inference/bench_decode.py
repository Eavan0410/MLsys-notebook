# prefill vs decode on one GPU, read against a measured roofline
# python bench_decode.py          full run
# python bench_decode.py --smoke  small test, works on cpu
import argparse
import json
import platform
import subprocess
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from kv_cache import ContiguousKVCache
from model import TinyGPT

VOCAB = 40
MODELS = {
    # ~100M params
    "small": dict(d_model=1536, n_layers=4, n_heads=24, n_kv_heads=6, max_len=1024),
    # ~5.6B params, few wide layers so reading the weights dominates a decode step
    "large": dict(d_model=8192, n_layers=8, n_heads=64, n_kv_heads=16, max_len=1024),
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device, warmup, repeats, setup=None):
    # returns median, p10, p90 in seconds. setup() is not timed
    for _ in range(warmup):
        if setup:
            setup()
        fn()
    times = []
    for _ in range(repeats):
        if setup:
            setup()
        if device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            sync(device)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 1e3)
        else:
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    times.sort()
    n = len(times)
    return {"median": times[n // 2], "p10": times[int(0.1 * (n - 1))], "p90": times[round(0.9 * (n - 1))], "n": n}


def check(device, cfg):
    torch.set_float32_matmul_precision("highest")  # plain fp32, no TF32
    torch.manual_seed(0)
    cpu_model = TinyGPT(VOCAB, **cfg).eval()
    dev_model = TinyGPT(VOCAB, **cfg).eval()
    dev_model.load_state_dict(cpu_model.state_dict())
    dev_model = dev_model.to(device)
    prompts = torch.randint(0, VOCAB, (8, 128), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        c_cache, d_cache = ContiguousKVCache(), ContiguousKVCache()
        c_pre = cpu_model(prompts, c_cache)
        d_pre = dev_model(prompts.to(device), d_cache)
        nxt = c_pre[:, -1:].argmax(-1)
        c_dec = cpu_model(nxt, c_cache, pos_offset=128)
        nxt_dev = nxt.to(device)
        sync(device)
        syncs = []
        if device.type == "cuda":
            torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d_dec = dev_model(nxt_dev, d_cache, pos_offset=128)
        if device.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")
        syncs = sorted({str(w.message).splitlines()[0] for w in caught if "synchroniz" in str(w.message).lower()})
    err = max((c_pre - d_pre.cpu()).abs().max().item(), (c_dec - d_dec.cpu()).abs().max().item())
    return {"max_abs_err": err, "passed": err < 1e-3, "syncs_in_decode_step": syncs}


def calibrate(device, dtype, width, batches, warmup, repeats):
    # small batch -> bandwidth, large batch -> peak flops
    w = torch.randn(width, width, device=device, dtype=dtype)
    esize = w.element_size()
    rows = []
    for b in batches:
        x = torch.randn(width, b, device=device, dtype=dtype)
        t = time_fn(lambda: w @ x, device, warmup, repeats)
        flops = 2 * width * width * b
        n_bytes = (width * width + 2 * width * b) * esize
        rows.append({"batch": b, "flop_per_byte": flops / n_bytes, "time": t,
                     "gflops": flops / t["median"] / 1e9, "gbps": n_bytes / t["median"] / 1e9})
    bandwidth = max(r["gbps"] for r in rows) * 1e9
    peak = max(r["gflops"] for r in rows) * 1e9
    del w
    return {"bandwidth": bandwidth, "peak": peak, "ridge": peak / bandwidth, "rows": rows}


def linear_weight_count(model):
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))


def build(cfg, device, dtype):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = TinyGPT(VOCAB, **cfg).eval()
    return model.to(device=device, dtype=dtype)


def phase_times(model, device, prompt_len, batch, warmup, repeats):
    prompts = torch.randint(0, VOCAB, (batch, prompt_len), generator=torch.Generator().manual_seed(0)).to(device)
    with torch.no_grad():
        prefilled = ContiguousKVCache()
        next_tokens = model(prompts, prefilled)[:, -1:].argmax(-1)
    state = {}

    def reset():  # fresh copy of the cache for each decode run
        cache = ContiguousKVCache()
        cache.k, cache.v = dict(prefilled.k), dict(prefilled.v)
        state["cache"] = cache

    def prefill():
        with torch.no_grad():
            model(prompts, ContiguousKVCache())

    def decode():
        with torch.no_grad():
            model(next_tokens, state["cache"], pos_offset=prompt_len)

    t_pre = time_fn(prefill, device, warmup, repeats)
    t_dec = time_fn(decode, device, warmup, max(repeats, 20), setup=reset)
    return t_pre, t_dec


def roofline_time(flops, n_bytes, peak, bandwidth):
    return max(flops / peak, n_bytes / bandwidth)


def profile_call(fn, device, setup=None):
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    if setup:
        setup()
    fn()
    sync(device)
    if setup:
        setup()
    with profile(activities=acts) as prof:
        t0 = time.perf_counter()
        fn()
        sync(device)
        wall = time.perf_counter() - t0
    kernels = [e for e in prof.events() if getattr(e, "device_type", None) is not None
               and str(e.device_type).endswith("CUDA") and e.device_time_total > 0]
    kernel_us = sum(e.device_time_total for e in kernels)
    by_op = {}
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", 0) or 0
        if t > 0:
            by_op[e.key] = by_op.get(e.key, 0) + t
    top = sorted(by_op.items(), key=lambda kv: -kv[1])[:5]
    return {"wall_ms": wall * 1e3, "kernel_ms": kernel_us / 1e3, "n_kernels": len(kernels),
            "gpu_busy": (kernel_us / 1e3) / (wall * 1e3) if wall else 0.0,
            "top_ops_ms": [(k, v / 1e3) for k, v in top]}


def environment(device):
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda}
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name()
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True)
        env["driver"] = out.stdout.strip()
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        models = {"small": dict(d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, max_len=256)}
        width, batches, prompt_lens, phase_batches = 512, [1, 64], [16], [1, 4]
        warmup, repeats = 1, 3
    else:
        assert device.type == "cuda", "the full run needs a GPU; use --smoke to test on a CPU"
        models = MODELS
        width, batches = 8192, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        prompt_lens, phase_batches = [128, 512], [1, 8, 32]
        warmup, repeats = 3, 10
    torch.set_float32_matmul_precision("highest")  # fp32 stays real fp32

    results = {"environment": environment(device), "models": {}, "check": None,
               "calibration": {}, "phases": [], "profile": []}
    print(json.dumps(results["environment"]))

    print("\n[0] check")
    results["check"] = check(device, models["small"])
    print(results["check"])

    print("\n[1] calibrate")
    for name, dtype in DTYPES.items():
        cal = calibrate(device, dtype, width, batches, warmup, repeats)
        results["calibration"][name] = cal
        print(f"{name}: bandwidth {cal['bandwidth'] / 1e9:.0f} GB/s, peak {cal['peak'] / 1e12:.2f} TFLOP/s, "
              f"ridge {cal['ridge']:.1f} FLOP/byte")

    print("\n[2] phases")
    print(f"{'model':>6} {'dtype':>5} {'prompt':>6} {'batch':>5} {'phase':>8} {'FLOP/B':>7} "
          f"{'median ms':>10} {'p10-p90 ms':>15} {'roofline ms':>11} {'of roofline':>11} {'tokens/s':>10}")
    for mname, cfg in models.items():
        for dname, dtype in DTYPES.items():
            model = build(cfg, device, dtype)
            n_lin = linear_weight_count(model)
            w_bytes = n_lin * torch.finfo(dtype).bits // 8
            results["models"][mname] = {"config": cfg, "params": sum(p.numel() for p in model.parameters()),
                                        "linear_weights": n_lin}
            cal = results["calibration"][dname]
            for P in prompt_lens:
                for b in phase_batches:
                    t_pre, t_dec = phase_times(model, device, P, b, warmup, repeats)
                    for phase, tokens, t in [("prefill", b * P, t_pre), ("decode", b, t_dec)]:
                        flops = 2 * tokens * n_lin
                        pred = roofline_time(flops, w_bytes, cal["peak"], cal["bandwidth"])
                        row = {"model": mname, "dtype": dname, "prompt": P, "batch": b, "phase": phase,
                               "flop_per_byte": flops / w_bytes, "time": t, "roofline_s": pred,
                               "tokens_per_s": tokens / t["median"]}
                        results["phases"].append(row)
                        print(f"{mname:>6} {dname:>5} {P:>6} {b:>5} {phase:>8} {flops / w_bytes:>7.1f} "
                              f"{t['median'] * 1e3:>10.2f} {t['p10'] * 1e3:>7.2f}-{t['p90'] * 1e3:<7.2f} "
                              f"{pred * 1e3:>11.2f} {pred / t['median']:>11.0%} {tokens / t['median']:>10,.0f}")

            # profile one prefill and one decode step
            P, b = 128, 8
            prompts = torch.randint(0, VOCAB, (b, P), generator=torch.Generator().manual_seed(0)).to(device)
            with torch.no_grad():
                prefilled = ContiguousKVCache()
                nxt = model(prompts, prefilled)[:, -1:].argmax(-1)
            state = {}

            def reset():
                c = ContiguousKVCache()
                c.k, c.v = dict(prefilled.k), dict(prefilled.v)
                state["c"] = c

            def prefill_call():
                with torch.no_grad():
                    model(prompts, ContiguousKVCache())

            def decode_call():
                with torch.no_grad():
                    model(nxt, state["c"], pos_offset=P)

            for phase, fn, setup in [("prefill", prefill_call, None), ("decode", decode_call, reset)]:
                try:
                    prof = profile_call(fn, device, setup)
                except Exception as exc:
                    prof = {"error": repr(exc), "wall_ms": 0, "kernel_ms": 0, "n_kernels": 0,
                            "gpu_busy": 0, "top_ops_ms": []}
                prof.update({"model": mname, "dtype": dname, "phase": phase, "prompt": P, "batch": b})
                results["profile"].append(prof)
            del model, prefilled
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\n[3] profile (prompt 128, batch 8)")
    print(f"{'model':>6} {'dtype':>5} {'phase':>8} {'wall ms':>9} {'kernel ms':>10} {'kernels':>8} {'GPU busy':>9}  top ops")
    for p in results["profile"]:
        tops = ", ".join(f"{k} {v:.2f}" for k, v in p["top_ops_ms"][:3])
        print(f"{p['model']:>6} {p['dtype']:>5} {p['phase']:>8} {p['wall_ms']:>9.2f} {p['kernel_ms']:>10.2f} "
              f"{p['n_kernels']:>8} {p['gpu_busy']:>9.0%}  {tops}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    name = "smoke.json" if args.smoke else "decode_results.json"
    (out / name).write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out / name}")


if __name__ == "__main__":
    main()
