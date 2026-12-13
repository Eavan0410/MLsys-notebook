"""Use fresh seeds after choosing the target on seeds 100–119."""

from pathlib import Path
import json
import numpy as np
from game import HAND, play


def main():
    fit = json.loads(Path("results/game.json").read_text())
    rows = {}
    for k, w in [
        ("hand", HAND),
        ("raw", fit["coefficients"][:3]),
        ("scaled", fit["scaled"][:3]),
    ]:
        for mode in ("greedy", "mean"):
            games = [play(seed, w, mode)[0] for seed in range(200, 220)]
            rows[k + "_" + mode] = games
            print(k, mode, np.mean([g["score"] for g in games]), flush=True)
    diff = np.array(
        [
            a["score"] - b["score"]
            for a, b in zip(rows["scaled_mean"], rows["hand_mean"])
        ]
    )
    means = np.random.default_rng(4701).choice(diff, (10000, len(diff))).mean(1)
    rows["scaled_minus_hand"] = dict(
        mean=float(diff.mean()),
        wins=int((diff > 0).sum()),
        paired_bootstrap95=np.quantile(means, [0.025, 0.975]).tolist(),
    )
    Path("results/holdout.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
