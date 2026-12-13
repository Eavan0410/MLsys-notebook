"""Score boards after a move, before the next tile spawns."""

from functools import lru_cache
from random import Random

LINES = [
    tuple(tuple(4 * r + c for c in range(4)) for r in range(4)),
    tuple(tuple(4 * r + c for r in range(4)) for c in range(4)),
]
LINES += [tuple(row[::-1] for row in axis) for axis in LINES]
SNAKE = (15, 14, 13, 12, 8, 9, 10, 11, 7, 6, 5, 4, 0, 1, 2, 3)
EDGES = [(i, j) for axis in LINES[:2] for row in axis for i, j in zip(row, row[1:])]
HAND = (1, 2, 1)


@lru_cache(maxsize=8192)
def merge(line):
    values = [v for v in line if v]
    out, gain = [], 0
    while values:
        v = values.pop(0)
        if values and v == values[0]:
            v += values.pop(0)
            gain += v
        out.append(v)
    return tuple(out + [0] * (4 - len(out))), gain


@lru_cache(maxsize=20000)
def moves(board):
    legal = []
    for axis in LINES:
        nxt, score = list(board), 0
        for row in axis:
            values, gain = merge(tuple(board[i] for i in row))
            score += gain
            for i, v in zip(row, values):
                nxt[i] = v
        if tuple(nxt) != board:
            legal.append((tuple(nxt), score))
    return legal


@lru_cache(maxsize=50000)
def features(board):
    snake = sum(w * v for w, v in zip(SNAKE, board)) / sum(board)
    pairs = sum(board[i] != 0 and board[i] == board[j] for i, j in EDGES)
    return snake, board.count(0), pairs


def insert(board, i, v):
    return board[:i] + (v,) + board[i + 1 :]


def spawn(board, rng):
    empty = [i for i, v in enumerate(board) if not v]
    return insert(
        board, empty[int(rng.random() * len(empty))], 2 if rng.random() < 0.9 else 4
    )


class BudgetReached(Exception):
    pass


def choose(options, weights, mode, budget=None):
    """Discard partial searches to avoid favoring earlier moves."""
    a, b, c = weights
    calls = 0

    def value(state):
        nonlocal calls
        if budget is not None and calls >= budget:
            raise BudgetReached
        calls += 1
        x, y, z = features(state)
        return a * x + b * y + c * z

    def lookahead(option):
        state = option[0]
        if mode == "greedy":
            return value(state)
        expected = 0
        for tile, probability in ((2, 0.9), (4, 0.1)):
            scores = []
            for i, v in enumerate(state):
                if not v:
                    replies = moves(insert(state, i, tile))
                    scores.append(max((value(s) for s, _ in replies), default=-10000))
            expected += probability * (
                min(scores) if mode == "worst" else sum(scores) / len(scores)
            )
        return expected

    if budget is not None:
        assert budget >= len(options)
        fallback = max(options, key=lambda option: value(option[0]))
    try:
        return max(options, key=lookahead), calls, mode != "greedy"
    except BudgetReached:
        return fallback, calls, False


def play(seed, weights=HAND, mode="greedy", limit=2000, budget=None):
    rng = Random(seed)
    board = spawn(spawn((0,) * 16, rng), rng)
    trajectory, calls, deep = [], 0, 0
    while len(trajectory) < limit and (options := moves(board)):
        (state, gain), cost, finished = choose(options, weights, mode, budget)
        deep += finished
        calls += cost
        trajectory.append((features(state), gain, sum(state)))
        board = spawn(state, rng)
    return (
        dict(
            seed=seed,
            score=sum(r[1] for r in trajectory),
            tile=max(board),
            turns=len(trajectory),
            deep=deep,
            leaves=calls,
            capped=bool(moves(board)),
        ),
        trajectory,
    )
