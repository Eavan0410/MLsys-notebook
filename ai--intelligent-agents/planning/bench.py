import json
from pathlib import Path
import time
import numpy as np
from game import HAND, play


def fit():
    samples = []
    for seed in range(60):
        _, path = play(seed)
        for i, (x, _, mass) in enumerate(path):
            gain = sum(g for _, g, _ in path[i + 1 : i + 17])
            samples.append([*x, 1, gain, gain / mass])
    data = np.array(samples)
    w = np.linalg.lstsq(data[:, :-2], data[:, -2:], rcond=None)[0]
    # The intercept cancels when ranking moves.
    return w.T.tolist(), len(data)


def main():
    (w, scaled), n = fit()
    print(w, n, flush=True)
    result = dict(fit_rows=n, coefficients=w, scaled=scaled, policies={})
    for name, mode, weights in [
        ("hand", "greedy", HAND),
        ("no_snake", "greedy", (0, 2, 1)),
        ("no_empty", "greedy", (1, 0, 1)),
        ("no_pairs", "greedy", (1, 2, 0)),
        ("learned", "greedy", w[:3]),
        ("expectimax", "mean", HAND),
        ("conservative", "worst", HAND),
        ("learned_search", "mean", w[:3]),
        ("scaled", "greedy", scaled[:3]),
        ("scaled_search", "mean", scaled[:3]),
    ]:
        rows = []
        for seed in range(100, 120):
            start = time.process_time()
            row, _ = play(seed, weights, mode)
            row["cpu_seconds"] = time.process_time() - start
            rows.append(row)
        result["policies"][name] = rows
        print(name, np.mean([r["score"] for r in rows]), flush=True)
    Path("results/game.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
