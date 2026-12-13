import json
from pathlib import Path
from random import Random
import numpy as np
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from diagnose import examples
from game import HAND, features, insert, moves, spawn


def models(seed):
    return {
        "tree": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=32, random_state=seed
        ),
        "forest": RandomForestRegressor(
            n_estimators=64,
            max_depth=10,
            min_samples_leaf=16,
            max_features=2,
            random_state=seed,
            n_jobs=1,
        ),
        "mlp": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    batch_size=256,
                    max_iter=400,
                    tol=1e-5,
                    n_iter_no_change=10,
                    random_state=seed,
                ),
            ),
            transformer=StandardScaler(),
        ),
    }


def evaluate_batch(options, model, depth):
    """Batch leaf predictions across games."""
    if depth == 1:
        return model.predict(np.array([features(s) for s, _ in options]))
    leaves, counts, probs, offsets = [], [], [], []
    for s, _ in options:
        offsets.append(len(counts))
        empty = [i for i, v in enumerate(s) if not v]
        for tile, p in ((2, 0.9), (4, 0.1)):
            for i in empty:
                replies = moves(insert(s, i, tile))
                counts.append(len(replies))
                probs.append(p / len(empty))
                leaves.extend(features(child) for child, _ in replies)
    values = np.full(len(counts), -10000.0)
    valid = np.array(counts) > 0
    if leaves:
        pred = model.predict(np.asarray(leaves))
        starts = np.cumsum(counts) - counts
        values[valid] = np.maximum.reduceat(pred, starts[valid])
    return np.add.reduceat(values * probs, offsets)


def games(model, depth, seeds, hand_tie=False):
    rngs = [Random(s) for s in seeds]
    boards = [spawn(spawn((0,) * 16, r), r) for r in rngs]
    stats = [dict(seed=s, turns=0, score=0, ties=0) for s in seeds]
    for _ in range(2000):
        groups = [moves(b) for b in boards]
        options = [option for group in groups for option in group]
        if not options:
            break
        values = evaluate_batch(options, model, depth)
        start = 0
        for i, group in enumerate(groups):
            if not group:
                continue
            scores = values[start : start + len(group)]
            start += len(group)
            # Ignore roundoff when breaking ties by move order.
            top = np.flatnonzero(
                np.isclose(scores, scores.max(), rtol=1e-12, atol=1e-12)
            )
            index = top[0]
            if hand_tie and len(top) > 1:
                index = max(top, key=lambda j: np.dot(features(group[j][0]), HAND))
            state, gain = group[index]
            stats[i]["ties"] += int(len(top) > 1)
            stats[i]["score"] += gain
            stats[i]["turns"] += 1
            boards[i] = spawn(state, rngs[i])
    for row, b in zip(stats, boards):
        row.update(tile=max(b), capped=bool(moves(b)))
    return stats


def run():
    train = examples(range(60))
    test = examples(range(300, 320))
    data = dict(
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        train=len(train),
        test=len(test),
        runs={},
    )
    for target in ("raw", "scaled"):
        y = train[:, -1].copy()
        if target == "scaled":
            y /= train[:, 4]
        for name, model in models(4701).items():
            model.fit(train[:, :3], y)
            predicted = model.predict(test[:, :3])
            if target == "scaled":
                predicted *= test[:, 4]
            error = predicted - test[:, -1]
            row = dict(
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error**2).mean()))
            )
            if name == "mlp":
                row["epochs"] = model.regressor_[-1].n_iter_
            for depth in (1, 2):
                scores = games(model, depth, range(200, 220))
                row[str(depth)] = scores
                print(
                    target,
                    name,
                    depth,
                    row["mae"],
                    np.mean([r["score"] for r in scores]),
                    flush=True,
                )
            if name in ("tree", "forest"):
                row["hand_tie"] = games(model, 1, range(200, 220), hand_tie=True)
            data["runs"][name + "_" + target] = row
    Path("results/models.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
