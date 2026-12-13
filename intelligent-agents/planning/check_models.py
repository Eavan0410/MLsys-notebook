from random import Random
import numpy as np
from game import features, insert, moves, play, spawn, HAND
from models import evaluate_batch, games, models
from diagnose import examples


class Linear:
    def predict(self, x):
        return x @ HAND


def slow(s, tree):
    empty = [i for i, v in enumerate(s) if not v]
    answer = 0
    for tile, p in ((2, 0.9), (4, 0.1)):
        for i in empty:
            replies = moves(insert(s, i, tile))
            value = max(
                (tree.predict([features(b)])[0] for b, _ in replies), default=-10000
            )
            answer += value * p / len(empty)
    return answer


def main():
    data = examples(range(2))
    tree = models(4701)["tree"].fit(data[:, :3], data[:, -1])
    rng = Random(170)
    boards = [spawn((0,) * 16, rng), (2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 4, 2, 4, 0)]
    options = [(s, 0) for s in boards]
    np.testing.assert_allclose(
        evaluate_batch(options, tree, 2), [slow(s, tree) for s in boards]
    )
    np.testing.assert_allclose(
        evaluate_batch(options, tree, 1), tree.predict([features(s) for s in boards])
    )
    for depth, mode in [(1, "greedy"), (2, "mean")]:
        for row in games(Linear(), depth, [100, 101]):
            ref, _ = play(row["seed"], mode=mode)
            assert all(
                row[k] == ref[k] for k in ("score", "turns", "tile", "capped")
            ), (row, ref)
    print(
        "Batched tree scores match enumeration. Linear game replays match both depths."
    )


if __name__ == "__main__":
    main()
