from pathlib import Path
from random import Random
import json
import numpy as np
from game import HAND, choose, features, moves, play, spawn


def examples(seeds):
    rows = []
    for seed in seeds:
        _, path = play(seed)
        for i, (x, _, mass) in enumerate(path):
            points = sum(v for _, v, _ in path[i + 1 : i + 17])
            rows.append([*x, 1, mass, points])
    return np.array(rows)


def forecast(fit):
    train = examples(range(60))
    data = examples(range(300, 320))
    target = data[:, -1]
    raw = data[:, :4] @ fit["coefficients"]
    scaled = (data[:, :4] @ fit["scaled"]) * data[:, 4]
    baseline = np.full_like(target, train[:, -1].mean())
    errors = {}
    for name, pred in [("constant", baseline), ("raw", raw), ("scaled", scaled)]:
        residual = pred - target
        errors[name] = dict(
            mae=float(np.abs(residual).mean()),
            rmse=float(np.sqrt((residual**2).mean())),
        )
    return dict(n=len(data), mean_points=float(target.mean()), errors=errors)


def rollout(state, seed):
    """Exclude the points from the candidate move, as in training."""
    rng = Random(seed)
    score = 0
    for _ in range(16):
        options = moves(spawn(state, rng))
        if not options:
            break
        (state, gain), _, _ = choose(options, HAND, "greedy")
        score += gain
    return score


def compare(fit):
    weights = {
        "hand": HAND,
        "raw": fit["coefficients"][:3],
        "scaled": fit["scaled"][:3],
    }
    rows = []
    for seed in range(300, 320):
        rng = Random(seed)
        board = spawn(spawn((0,) * 16, rng), rng)
        for turn in range(2000):
            options = moves(board)
            if not options:
                break
            best = {k: choose(options, w, "greedy")[0][0] for k, w in weights.items()}
            if turn % 25 == 0 and len(options) > 1:
                trials = [seed * 100000 + turn * 16 + i for i in range(16)]
                scores = {
                    s: sum(rollout(s, t) for t in trials) / len(trials)
                    for s, _ in options
                }
                gains = dict(options)
                rows.append(
                    dict(
                        seed=seed,
                        turn=turn,
                        best=max(scores.values()),
                        best_with_move=max(scores[s] + gains[s] for s in scores),
                        immediate={k: gains[v] for k, v in best.items()},
                        chosen={k: scores[v] for k, v in best.items()},
                        empties={k: v.count(0) for k, v in best.items()},
                    )
                )
            board = spawn(best["hand"], rng)
    return rows


if __name__ == "__main__":
    fit = json.loads(Path("results/game.json").read_text())
    data = dict(prediction=forecast(fit), decisions=compare(fit))
    print(data["prediction"], len(data["decisions"]))
    for k in ("hand", "raw", "scaled"):
        print(
            k,
            np.mean([r["best"] - r["chosen"][k] for r in data["decisions"]]),
            np.mean([r["empties"][k] for r in data["decisions"]]),
        )
    Path("results/diagnostic.json").write_text(json.dumps(data, indent=2) + "\n")
