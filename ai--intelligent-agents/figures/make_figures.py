import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, GOLD, GREY = "#183557", "#008477", "#C45D23", "#63778B"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5DF",
        "axes.labelcolor": GREY,
        "text.color": NAVY,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.axisbelow": True,
    }
)


def read(key):
    return json.loads((ROOT / "results" / f"{key}.json").read_text())


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#E6EBF0")
    return fig, *axes


def save(fig, name):
    fig.set_constrained_layout_pads(w_pad=0.18, h_pad=0.15, wspace=0.07)
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=175)
    plt.close(fig)


def percent(ax):
    ax.set_ylim(0, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))


def search():
    data = read("search")
    fig, a, b = panels()
    depths = sorted({r["depth"] for r in data})
    for key, label, color in [
        ("dfs", "DFS", GREY),
        ("bfs", "BFS", GOLD),
        ("misplaced", "A* misplaced", NAVY),
        ("manhattan", "A* Manhattan", TEAL),
    ]:
        groups = [
            [r for r in data if r["method"] == key and r["depth"] == d] for d in depths
        ]
        a.plot(
            depths,
            [np.median([r["expanded"] for r in g]) for g in groups],
            ".-",
            color=color,
            label=label,
        )
        b.plot(
            depths,
            [np.mean([r["moves"] is not None for r in g]) for g in groups],
            ".-",
            color=color,
        )
    a.set_yscale("log")
    a.set_title("Median expansions, capped at 50,000")
    b.set_title("Fraction solved within budget")
    percent(b)
    for ax in (a, b):
        ax.set_xticks(depths)
        ax.set_xlabel("Shortest solution (moves)")
    a.legend(frameon=False, fontsize=9)
    save(fig, "search")


def planning():
    data = read("game")["policies"]
    budget = read("budget")
    fig, a, b = panels()
    x = np.arange(len(budget))
    y = [np.mean([r["score"] for r in rows]) for rows in budget.values()]
    a.plot(x, y, "o-", color=TEAL)
    a.set_xticks(x, list(budget))
    a.set_xlabel("Leaf evaluation budget per move")
    a.set_title("Mean score across 20 games")
    for j, (keys, name, c) in enumerate(
        [
            (["hand", "learned", "scaled"], "One move", NAVY),
            (["expectimax", "learned_search", "scaled_search"], "Two moves", TEAL),
        ]
    ):
        b.bar(
            np.arange(3) + (j - 0.5) * 0.36,
            [np.mean([r["score"] for r in data[k]]) for k in keys],
            0.36,
            label=name,
            color=c,
        )
    b.set_xticks(range(3), ["Hand-tuned", "Raw return", "Scaled return"])
    b.set_title("Same features, different targets")
    b.legend(ncol=2, loc="upper center", frameon=False)
    for ax in (a, b):
        ax.set_ylim(0, 24700)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    save(fig, "planning")


def vision():
    data = read("vision")
    fig, a, b = panels()
    for key, c in [("MLP", NAVY), ("CNN", TEAL)]:
        r = data["models"][key]
        a.plot(range(1, 25), r["online_train"], ".-", label=key, color=c)
        m = np.array(r["confusion"])
        b.plot(range(len(m)), m.diagonal() / m.sum(1), ".-", color=c)
    a.set_title("Accuracy during training")
    a.set_xticks([1, 4, 8, 12, 16, 20, 24])
    a.axvline(8, linestyle=":", color=GREY)
    a.set_xlabel("Epoch")
    a.legend(frameon=False)
    b.set_title("Test recall by letter after 24 epochs")
    b.set_xticks(range(len(m)), [chr(65 + i) for i in data["labels"]], fontsize=8)
    for ax in (a, b):
        percent(ax)
    save(fig, "vision")


def copy():
    data = read("copy")
    fig, a, b = panels()
    for i, r in enumerate(data):
        c = [NAVY, TEAL, GREY, GOLD][i]
        label = f"{r['seed']}  /  4–{r['longest']}"
        rows = r["rows"]
        a.plot(
            [x["length"] for x in rows],
            [x["exact"] / x["n"] for x in rows],
            marker=".",
            color=c,
            label=label,
            lw=1.8,
            linestyle="--" if i == 3 else "-",
        )
        hit = next(x for x in rows if x["length"] == 12)
        b.plot(
            range(1, 14),
            np.array(hit["position_hits"]) / hit["n"],
            marker=".",
            color=c,
            linestyle="--" if i == 3 else "-",
        )
    a.set_xticks([4, 8, 10, 12, 16, 20])
    a.set_xlabel("Payload length")
    a.set_title("Exact copies out of 512 strings")
    a.legend(
        frameon=False,
        fontsize=9,
        loc="lower left",
        title="Seed / train lengths",
        title_fontsize=9,
    )
    b.set_xticks(range(1, 14), [*range(1, 13), "EOS"], fontsize=8)
    b.set_title("Token accuracy on 12-symbol strings")
    b.set_xlabel("Output position")
    for ax in (a, b):
        percent(ax)
    save(fig, "copy")


def diagnostic():
    data = read("diagnostic")
    games = read("holdout")
    fig, a, b = panels()
    for ax, labels, values, title in [
        (
            a,
            ["Train mean", "Raw", "Scaled"],
            [
                data["prediction"]["errors"][k]["mae"]
                for k in ("constant", "raw", "scaled")
            ],
            "Mean absolute error in points",
        ),
        (
            b,
            ["Hand-tuned", "Raw", "Scaled"],
            [
                np.mean([r["score"] for r in games[k + "_greedy"]])
                for k in ("hand", "raw", "scaled")
            ],
            "Mean game score with one-move decisions",
        ),
    ]:
        bars = ax.bar(labels, values, color=[GREY, NAVY, TEAL], width=0.56)
        ax.bar_label(bars, labels=[f"{v:,.1f}" for v in values], padding=4)
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_title(title)
    a.set_xlabel("12,034 boards from 20 unseen games")
    b.set_xlabel("20 paired seeds per player")
    save(fig, "diagnostic")


def retail():
    data = read("retail")
    fig, a, b = panels()
    for j, (k, name, c) in enumerate(
        [
            ("greedy", "Greedy", GREY),
            ("tuned", "Tuned", NAVY),
            ("react", "ReAct", TEAL),
            ("faulty", "ReAct + faults", GOLD),
        ]
    ):
        row = data[k]
        a.bar(
            np.arange(3) + (j - 1.5) * 0.2,
            [
                row["by_kind"][t][0] / row["by_kind"][t][1]
                for t in ("complete", "ask", "multi")
            ],
            0.2,
            color=c,
        )
        x, y = 100 * row["usd_per_success"], row["passed"] / row["attempts"]
        lo, hi = row["task_bootstrap95"]
        b.errorbar(x, y, [[y - lo], [hi - y]], fmt="o", color=c, capsize=4)
        b.annotate(
            name,
            (x, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            color=c,
            fontsize=9,
        )
    a.set_xticks(range(3), ["Complete", "Ask", "Multi"])
    a.set_title("Reference runs by task type")
    b.set_title("Pass rate with task bootstrap intervals")
    b.set_xlabel("US cents per successful request")
    b.set_xlim(0.55, 1.98)
    for ax in (a, b):
        percent(ax)
    save(fig, "retail")


def models():
    data = read("comparison")
    hold = read("holdout")
    fig, a, b = panels()
    for ax, depth, suffix, title in [
        (a, "1", "greedy", "One move"),
        (b, "2", "mean", "Two moves"),
    ]:
        for offset, target, label, c in [
            (-0.18, "raw", "Raw return", NAVY),
            (0.18, "scaled", "Scaled return", TEAL),
        ]:
            v = [
                data[k + "_" + target][depth]["mean"]
                for k in ("linear", "tree", "forest", "mlp")
            ]
            ax.bar(np.arange(4) + offset, v, 0.34, color=c, label=label)
        hand = np.mean([x["score"] for x in hold["hand_" + suffix]])
        ax.axhline(hand, color=GOLD, ls="--", lw=1.6, label="Hand-tuned")
        ax.set_title(title + " · mean score over 20 seeds")
        ax.set_xticks(range(4), ["Linear", "Tree", "Forest", "MLP"])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylim(0, 24000)
    a.legend(frameon=False, loc="upper right")
    save(fig, "models")


if __name__ == "__main__":
    for draw in (search, planning, vision, copy, diagnostic, models, retail):
        draw()
