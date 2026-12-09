# makes the figures in this folder from the measured numbers in docs/
# python make_figures.py   (adds the L4 inference points if experiments/.../results/l4_results.json exists)
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
L4_RESULTS = HERE.parent / "experiments" / "l4_inference" / "results" / "l4_results.json"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, GRID = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": GRID,
    "ytick.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})

# L4 datasheet numbers (fp32)
L4_BW = 300e9
L4_FP32 = 30.3e12


def roofline():
    fig, ax = plt.subplots(figsize=(7, 4.4))
    xs = [10 ** (i / 20) for i in range(-50, 81)]
    ax.plot(xs, [min(L4_FP32, x * L4_BW) / 1e12 for x in xs], color=GRID, lw=2)
    ridge = L4_FP32 / L4_BW
    ax.annotate(f"L4 fp32 roof\nridge ≈ {ridge:.0f} FLOP/B", (ridge, L4_FP32 / 1e12), xytext=(8, -28),
                textcoords="offset points", color=GRID, fontsize=8)

    # (label, FLOP/byte, achieved TFLOP/s) from HW3, fp32
    kernels = [
        ("vector add, strided", 1 / 12, 72e9 / 12 / 1e12),
        ("vector add, coalesced", 1 / 12, 220e9 / 12 / 1e12),
        ("matmul 1024², tiled", 1024 / 6, 2 * 1024**3 / 0.942e-3 / 1e12),
        ("matmul 1024², register-blocked", 1024 / 6, 2 * 1024**3 / 0.510e-3 / 1e12),
    ]
    for label, x, y in kernels:
        ax.scatter(x, y, s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(label, (x, y), xytext=(6, -3), textcoords="offset points", fontsize=8, color=TEXT)
    handles = [ax.scatter([], [], s=40, color=BLUE, label="CUDA kernels (HW3)")]

    if L4_RESULTS.exists():
        res = json.loads(L4_RESULTS.read_text())
        pts = [r for r in res["phases"] if r["dtype"] == "fp32" and r["model"] == "large" and r["prompt"] == 128]
        for r in pts:
            n_lin = res["models"]["large"]["linear_weights"]
            tokens = r["batch"] * (r["prompt"] if r["phase"] == "prefill" else 1)
            y = 2 * tokens * n_lin / r["time"]["median"] / 1e12
            ax.scatter(r["flop_per_byte"], y, s=40, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{r['phase']} b={r['batch']}", (r["flop_per_byte"], y), xytext=(6, -3),
                        textcoords="offset points", fontsize=8, color=TEXT)
        handles.append(ax.scatter([], [], s=40, color=ORANGE, label="LLM prefill / decode, 1.4B fp32 (L4)"))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved TFLOP/s")
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "roofline_l4.png")


def training():
    # HW2 C6/C7: DistilBERT, batch 32 x 256, median step time on the L4
    labels = ["fp32", "torch.compile", "TF32 matmul", "AMP fp16"]
    ms = [299.6, 292.5, 164.8, 104.7]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.barh(labels[::-1], ms[::-1], color=BLUE, height=0.55)
    for b, v in zip(bars, ms[::-1]):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, f"{v:.1f} ms ({ms[0] / v:.2f}×)", va="center",
                fontsize=8, color=TEXT)
    ax.set_xlabel("training step time, ms (lower is better)")
    ax.set_xlim(0, 380)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(HERE / "training_step.png")


def kv_memory():
    # HW4 C5/C6: bytes held by KV cache for the same sequences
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
    kv_memory()
    print("done")
