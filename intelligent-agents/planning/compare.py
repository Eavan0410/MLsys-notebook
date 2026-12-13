import json
from pathlib import Path
import numpy as np


def read(key):
    return json.loads(Path(f"results/{key}.json").read_text())


def paired(a, b):
    assert [r["seed"] for r in a] == [r["seed"] for r in b] == list(range(200, 220))
    diff = np.array([x["score"] - y["score"] for x, y in zip(a, b)])
    boot = np.random.default_rng(4701).choice(diff, (10000, len(diff))).mean(1)
    return dict(
        delta=float(diff.mean()),
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def main():
    runs = read("models")["runs"]
    hold = read("holdout")
    errors = read("diagnostic")["prediction"]["errors"]
    for t in ["raw", "scaled"]:
        runs["linear_" + t] = {
            **errors[t],
            "1": hold[t + "_greedy"],
            "2": hold[t + "_mean"],
        }
    out = {}
    for key, r in runs.items():
        summary = dict(mae=r["mae"], rmse=r["rmse"])
        for d, suffix in [("1", "greedy"), ("2", "mean")]:
            games = r[d]
            scores = [g["score"] for g in games]
            v = dict(
                mean=float(np.mean(scores)),
                median=float(np.median(scores)),
                capped=sum(g["capped"] for g in games),
                vs_hand=paired(games, hold["hand_" + suffix]),
                vs_linear=paired(games, runs["linear_" + key.split("_")[1]][d]),
            )
            if key.endswith("_scaled"):
                v["vs_raw"] = paired(games, runs[key.replace("_scaled", "_raw")][d])
            if "ties" in games[0]:
                v["tie_rate"] = sum(g["ties"] for g in games) / sum(
                    g["turns"] for g in games
                )
            summary[d] = v
        if "hand_tie" in r:
            summary["hand_tie"] = dict(
                mean=float(np.mean([v["score"] for v in r["hand_tie"]])),
                vs_first=paired(r["hand_tie"], r["1"]),
            )
        out[key] = summary
    Path("results/comparison.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
