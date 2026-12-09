# quantization, pruning, paged KV cache and scheduling on a small trained decoder (CPU, ~3 min)
# python bench_compression.py --out ../results
import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_cache import BlockAllocator, ContiguousKVCache, PagedKVCache, SharedPagedKVCache, generate_cached, kv_cache_bytes
from model import TinyGPT
from pruning import mask_2_4, prune_mask
from quantization import fake_quant_ste, quantize_model_, weight_bytes
from scheduler import memory_aware_batching, required_blocks

torch.set_num_threads(1)  # small CPU workloads are noisy with many threads
BLOCK = 64


# ---------------------------------------------------------------- data: a tiny grammar, one token per character
def make_text(seed):
    who = ["the gpu", "a kernel", "the cache", "each warp", "the host", "a tensor", "the scheduler", "one block"]
    verb = ["loads", "stores", "copies", "reuses", "evicts", "fuses", "splits", "streams"]
    what = ["the tile", "a page", "every row", "the weights", "a token", "the scores", "the buffer", "each column"]
    how = ["twice", "in order", "on chip", "per step", "at once", "from memory", "without a sync", "in groups"]
    s = [f"{a} {b} {c} {d}. " for a in who for b in verb for c in what for d in how]
    random.Random(seed).shuffle(s)
    return "".join(s[:600]), "".join(s[600:640]), "".join(s[640:700])


TRAIN_T, CALIB_T, EVAL_T = make_text(0)
CHARS = sorted(set(TRAIN_T + CALIB_T + EVAL_T))
VOCAB = len(CHARS)
enc = lambda t: torch.tensor([CHARS.index(c) for c in t])
TRAIN, CALIB, EVAL = enc(TRAIN_T), enc(CALIB_T), enc(EVAL_T)


def windows(data, stride=16):
    starts = range(0, len(data) - BLOCK - 1, stride)
    return torch.stack([data[i:i + BLOCK] for i in starts]), torch.stack([data[i + 1:i + BLOCK + 1] for i in starts])


EVAL_X, EVAL_Y = windows(EVAL)
CALIB_X, _ = windows(CALIB)


def batches(gen):
    ix = torch.randint(0, len(TRAIN) - BLOCK - 1, (32,), generator=gen)
    return torch.stack([TRAIN[i:i + BLOCK] for i in ix]), torch.stack([TRAIN[i + 1:i + BLOCK + 1] for i in ix])


def train(model, steps=300, lr=3e-3, seed=0):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = batches(gen)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def time_it(fn, repeats=5):
    fn()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[repeats // 2]


# ---------------------------------------------------------------- paged cache adapter for the model
class PagedBatchCache:
    # one sequence per batch row; looks like ContiguousKVCache to the model
    def __init__(self, paged, seq_ids):
        self.paged, self.seq_ids = paged, seq_ids
        for s in seq_ids:
            paged.add_sequence(s)

    def update(self, layer, k, v):
        if layer == 0:
            self.starts = [self.paged.reserve(s, k.shape[2]) for s in self.seq_ids]
        ks, vs = [], []
        for b, s in enumerate(self.seq_ids):
            self.paged.write(s, layer, self.starts[b], k[b], v[b])
            kk, vv = self.paged.gather(s, layer)
            ks.append(kk)
            vs.append(vv)
        return torch.stack(ks), torch.stack(vs)


def held_bytes(paged):
    used = {b for table in paged.block_tables.values() for b in table}
    return len(used) * (paged.k_pool[:, 0].nbytes + paged.v_pool[:, 0].nbytes)


@torch.no_grad()
def generate_uncached(model, prompt, n_new):
    idx = prompt
    for _ in range(n_new):
        idx = torch.cat([idx, model(idx)[:, -1].argmax(-1, keepdim=True)], dim=1)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results")
    args = ap.parse_args()
    torch.manual_seed(0)
    res = {"vocab": VOCAB}

    model = train(TinyGPT(VOCAB))
    with torch.no_grad():
        ref_logp = F.log_softmax(model(EVAL_X), dim=-1)

    @torch.no_grad()
    def evaluate(m):
        logits = m(EVAL_X)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), EVAL_Y.reshape(-1)).item()
        kl = (ref_logp.exp() * (ref_logp - F.log_softmax(logits, -1))).sum(-1).mean().item()
        return loss, kl

    res["params"] = sum(p.numel() for p in model.parameters())
    res["eval_loss"] = evaluate(model)[0]
    print(f"TinyGPT {res['params']:,} params, eval loss {res['eval_loss']:.3f}")

    # 1. post-training quantization: accuracy vs estimated storage
    configs = [("int8 per-row", 8, None), ("int4 per-row", 4, None), ("int4 g32", 4, 32), ("int4 g16", 4, 16),
               ("int3 g16", 3, 16), ("int2 g16", 2, 16)]
    res["ptq"] = [{"config": "fp16", "eval_loss": res["eval_loss"], "kl": 0.0,
                   "bytes": 2 * res["params"]}]
    for name, bits, gs in configs:
        loss, kl = evaluate(quantize_model_(copy.deepcopy(model), bits, gs))
        res["ptq"].append({"config": name, "bits": bits, "group": gs, "eval_loss": loss, "kl": kl,
                           "bytes": weight_bytes(model, bits, gs)})
    print(f"{'config':<14}{'loss':>8}{'KL':>9}{'bytes':>10}")
    for r in res["ptq"]:
        print(f"{r['config']:<14}{r['eval_loss']:>8.3f}{r['kl']:>9.4f}{r['bytes']:>10,}")

    # 2. quantization-aware training with a straight-through estimator
    def qat(bits, gs, steps=150):
        q = copy.deepcopy(model).train()
        linears = [m for m in q.modules() if isinstance(m, nn.Linear)]
        for m in linears:
            m.forward = lambda x, m=m: F.linear(x, fake_quant_ste(m.weight, bits, gs))
        opt = torch.optim.AdamW(q.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(1)
        for _ in range(steps):
            x, y = batches(gen)
            loss = F.cross_entropy(q(x).reshape(-1, VOCAB), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        for m in linears:
            del m.forward
        return quantize_model_(q.eval(), bits, gs)

    res["qat"] = []
    for name, bits, gs in [("int4 per-row", 4, None), ("int3 g16", 3, 16), ("int2 g16", 2, 16)]:
        ptq = evaluate(quantize_model_(copy.deepcopy(model), bits, gs))
        q = evaluate(qat(bits, gs))
        res["qat"].append({"config": name, "ptq_loss": ptq[0], "ptq_kl": ptq[1], "qat_loss": q[0], "qat_kl": q[1]})
        print(f"QAT {name}: KL {ptq[1]:.4f} -> {q[1]:.4f}")

    # 3. pruning: magnitude vs Wanda (weight x input norm on calibration text), and 2:4
    with torch.no_grad():
        norms, hooks = {}, []
        for name, m in model.named_modules():
            if isinstance(m, nn.Linear):
                hooks.append(m.register_forward_hook(
                    lambda mod, inp, out, name=name: norms.__setitem__(name, inp[0].reshape(-1, inp[0].shape[-1]).norm(dim=0))))
        model(CALIB_X)
        for h in hooks:
            h.remove()

    def pruned(method, sparsity):
        p = copy.deepcopy(model)
        for name, m in p.named_modules():
            if isinstance(m, nn.Linear) and name != "head":
                mask = mask_2_4(m.weight) if method == "2:4" else \
                    prune_mask(m.weight, sparsity, norms[name] if method == "wanda" else None)
                m.weight.data *= mask
        return p

    res["pruning"] = []
    for method, sp in [("magnitude", 0.3), ("wanda", 0.3), ("magnitude", 0.5), ("wanda", 0.5),
                       ("magnitude", 0.7), ("wanda", 0.7), ("2:4", 0.5)]:
        loss, kl = evaluate(pruned(method, sp))
        res["pruning"].append({"method": method, "sparsity": sp, "eval_loss": loss, "kl": kl})
        print(f"prune {method} {sp:.0%}: KL {kl:.4f}")

    W = torch.randn(2048, 2048, generator=torch.Generator().manual_seed(0))
    X = torch.randn(2048, 16)
    res["sparse_matmul_ms"] = []
    for sp in [0.5, 0.9, 0.99]:
        Wp = W * (torch.rand(2048, 2048, generator=torch.Generator().manual_seed(1)) >= sp)
        Wc = Wp.to_sparse_csr()
        d, c = time_it(lambda: Wp @ X) * 1e3, time_it(lambda: Wc @ X) * 1e3
        res["sparse_matmul_ms"].append({"sparsity": sp, "dense": d, "csr": c})
        print(f"{sp:.0%} zeros: dense {d:.2f} ms, CSR {c:.2f} ms")

    # 4. paged KV cache: generate through it, then compare memory
    prompt = torch.stack([EVAL[0:8], EVAL[100:108], EVAL[300:308]])
    dims = (model.n_layers, model.n_kv_heads, model.head_dim)
    paged = PagedKVCache(BlockAllocator(64), *dims, block_size=4)
    same = torch.equal(generate_cached(model, prompt, 30, PagedBatchCache(paged, [0, 1, 2])),
                       generate_uncached(model, prompt, 30))
    res["paged"] = {"matches_uncached": same, "occupied": held_bytes(paged),
                    "payload": kv_cache_bytes(*dims, 37, 3, 4),
                    "pool": paged.k_pool.nbytes + paged.v_pool.nbytes,
                    "contiguous_max_len_128": kv_cache_bytes(*dims, 128, 3, 4)}
    print("paged:", res["paged"])

    # 4 sequences that share a 30-token prompt and add 10 tokens each
    shared = SharedPagedKVCache(BlockAllocator(64), *dims, block_size=4)
    shared.add_sequence("prompt")
    shared.reserve("prompt", 30)
    independent = PagedKVCache(BlockAllocator(64), *dims, block_size=4)
    for i in range(4):
        shared.fork("prompt", i)
        shared.reserve(i, 10)
        independent.add_sequence(i)
        independent.reserve(i, 40)
    shared.free_sequence("prompt")
    res["prefix_sharing"] = {"shared": held_bytes(shared), "independent": held_bytes(independent)}
    print("prefix sharing:", res["prefix_sharing"])

    # 5. memory-aware scheduling: same KV capacity, two block sizes
    g = torch.Generator().manual_seed(1)
    arrivals = torch.randint(0, 256, (100,), generator=g).sort().values.tolist()
    prompts = torch.randint(16, 257, (100,), generator=g).tolist()
    outputs = torch.randint(1, 97, (100,), generator=g).tolist()
    trace = list(zip(arrivals, prompts, outputs))
    capacity, max_batch = 768, 8
    res["scheduling"] = []
    for bs in (16, 128):
        reqs = [(a, n, required_blocks(p, n, bs)) for a, p, n in trace]
        waste = sum(blk * bs - (p + n - 1) for (_, p, n), (_, _, blk) in zip(trace, reqs)) / len(trace)
        finish = memory_aware_batching(reqs, max_batch, capacity // bs)
        lat = torch.tensor([f - a for (a, _, _), f in zip(reqs, finish)], dtype=torch.float)
        row = {"block_size": bs, "blocks": capacity // bs, "mean_wasted_slots": waste,
               "tokens_per_step": sum(n for _, n, _ in reqs) / max(finish),
               "mean_latency": lat.mean().item(), "p99_latency": lat.quantile(0.99).item()}
        res["scheduling"].append(row)
        print("scheduling:", row)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "compression.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'compression.json'}")


if __name__ == "__main__":
    main()
