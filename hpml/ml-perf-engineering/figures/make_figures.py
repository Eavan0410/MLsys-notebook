# makes the figures in this folder from the files in ../results
# python make_figures.py
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, GRID = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": GRID,
    "ytick.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def jsonl(name):
    return [json.loads(l)
            for l in (RESULTS / name).read_text().splitlines() if l.startswith("{")]


DEC = json.loads((RESULTS / "decode_results.json").read_text())
BW = DEC["calibration"]["fp32"]["bandwidth"]
PEAK = DEC["calibration"]["fp32"]["peak"]
GPU = DEC["environment"].get("gpu", "GPU").replace("NVIDIA GeForce ", "")


def params_label(model):
    return f"{DEC['models'][model]['params'] / 1e9:.1f}B" if DEC["models"][model]["params"] > 1e9 \
        else f"{DEC['models'][model]['params'] / 1e6:.0f}M"


def label_point(ax, x, y, text, dx=6, dy=-3, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=TEXT, ha=ha)


def roofline():
    fig, ax = plt.subplots(figsize=(7, 4.4))
    xs = [10 ** (i / 20) for i in range(-50, 81)]
    ax.plot(xs, [min(PEAK, x * BW) / 1e12 for x in xs], color=GRID, lw=2)
    ridge = PEAK / BW
    ax.text(ridge * 3, 0.02, f"{GPU} fp32 roof (measured)\n{BW / 1e9:.0f} GB/s, {PEAK / 1e12:.1f} TFLOP/s\n"
            f"ridge ≈ {ridge:.0f} FLOP/B", color=GRID, fontsize=8)

    # hand-written kernels, fp32
    vec = [r for r in jsonl("vecadd.jsonl")]
    n_max = max(r["n"] for r in vec)
    for r in vec:
        if r["n"] == n_max:
            y = r["gbps"] / 12 / 1000  # 1 FLOP per 12 bytes
            ax.scatter(1 / 12, y, s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
            label_point(ax, 1 / 12, y, f"vector add, {r['variant']}")
    for r in jsonl("matmul.jsonl"):
        if r["n"] == 4096:
            ax.scatter(r["n"] / 6, r["tflops"], s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
            name = "cuBLAS" if r["variant"] == "cublas" else r["variant"]
            label_point(ax, r["n"] / 6, r["tflops"], f"matmul 4096², {name}", 6, -20 if name == "cuBLAS" else -10)
    handles = [ax.scatter([], [], s=40, color=BLUE, label="matmul / vector add kernels")]

    # LLM decoder, fp32, prompt 128
    prefill_pts = []
    for r in DEC["phases"]:
        if r["dtype"] != "fp32" or r["prompt"] != 128:
            continue
        if r["model"] == "small" and not (r["phase"] == "decode" and r["batch"] == 1):
            continue
        n_lin = DEC["models"][r["model"]]["linear_weights"]
        tokens = r["batch"] * (r["prompt"] if r["phase"] == "prefill" else 1)
        y = 2 * tokens * n_lin / r["time"]["median"] / 1e12
        color = ORANGE if r["model"] == "large" else AQUA
        ax.scatter(r["flop_per_byte"], y, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        if r["phase"] == "prefill":
            prefill_pts.append((r["flop_per_byte"], y))
        else:
            label_point(ax, r["flop_per_byte"], y, f"decode b={r['batch']}")
    if prefill_pts:  # one label above the roof for all prefill points
        ax.annotate("prefill, batch 1 / 8 / 32", (prefill_pts[-1][0], prefill_pts[-1][1]),
                    xytext=(-40, 34), textcoords="offset points", fontsize=8, color=TEXT, ha="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6))
    handles.append(ax.scatter([], [], s=40, color=ORANGE, label=f"LLM {params_label('large')}, prompt 128"))
    handles.append(ax.scatter([], [], s=40, color=AQUA, label=f"LLM {params_label('small')}"))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved TFLOP/s")
    ax.set_ylim(5e-3, PEAK / 1e12 * 5)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "roofline.png")


def training():
    t = json.loads((RESULTS / "train_results.json").read_text())
    rows = [("fp32", t["precision"]["fp32"]["median"]),
            ("torch.compile", t["compile"]["compiled_ms"]["median"]),
            ("TF32 matmul", t["precision"]["tf32"]["median"]),
            ("AMP fp16", t["precision"]["amp_fp16"]["median"])]
    base = rows[0][1]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=BLUE, height=0.55)
    for b, (_, v) in zip(bars, rows[::-1]):
        ax.text(v + base * 0.01, b.get_y() + b.get_height() / 2, f"{v:.1f} ms ({base / v:.2f}×)", va="center",
                fontsize=8, color=TEXT)
    ax.set_xlabel("training step time, ms (lower is better)")
    ax.set_xlim(0, base * 1.3)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(HERE / "training_step.png")


def decode():
    # decode step time vs batch: eager vs CUDA graph, dashed line = time to read the weights once
    rows = json.loads((RESULTS / "graphs.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, model in zip(axes, ["small", "large"]):
        pts = sorted((r for r in rows if r["model"] == model), key=lambda r: r["batch"])
        b = [r["batch"] for r in pts]
        for key, color, name in [("eager_s", ORANGE, "eager"), ("graph_s", AQUA, "CUDA graph")]:
            ms = [r[key]["median"] * 1e3 for r in pts]
            ax.plot(b, ms, marker="o", lw=2, color=color)
            label_point(ax, b[-1], ms[-1], name, 6, 0)
        if pts[0]["weight_read_ms"]:
            ax.axhline(pts[0]["weight_read_ms"], color=GRID, lw=1, ls="--")
        ax.set_title(f"{params_label(model)} model, bf16", fontsize=9, loc="left", color=TEXT)
        ax.set_xscale("log", base=2)
        ax.set_xticks(b, [str(x) for x in b])
        ax.set_xlabel("batch size")
        ax.set_xlim(0.8, b[-1] * 3)
        ax.set_ylim(0, None)
        ax.grid(True, color="#e5e5e5", lw=0.8)
    axes[0].set_ylabel("decode step, ms")
    fig.tight_layout()
    fig.savefig(HERE / "decode.png")


def kv_memory():
    # paged KV cache test from inference/ (3 sequences x 37 tokens; prefix sharing)
    groups = [
        ("3 seqs × 37 tokens", [("contiguous, max_len 128", 196_608), ("paged pool", 131_072),
                                ("paged, occupied", 61_440), ("actual payload", 56_832)]),
        ("prefix sharing", [("independent copies", 81_920), ("shared + copy-on-write", 38_912)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), gridspec_kw={"width_ratios": [4, 2.3]})
    for ax, (title, rows) in zip(axes, groups):
        names = [r[0] for r in rows][::-1]
        vals = [r[1] / 1024 for r in rows][::-1]
        bars = ax.barh(names, vals, color=AQUA, height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v + 3, b.get_y() + b.get_height() / 2, f"{v:.0f} KiB", va="center", fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlim(0, max(vals) * 1.3)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("KiB")
    fig.tight_layout()
    fig.savefig(HERE / "kv_cache_memory.png")


if __name__ == "__main__":
    roofline()
    training()
    decode()
    kv_memory()
    print("done")
