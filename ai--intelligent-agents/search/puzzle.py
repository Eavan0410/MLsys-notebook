from collections import deque
from heapq import heappop, heappush
from itertools import count
import json
from pathlib import Path
from random import Random
from time import perf_counter

GOAL = tuple(range(9))
DIST = [[abs(i // 3 - j // 3) + abs(i % 3 - j % 3) for j in GOAL] for i in GOAL]
ADJ = [
    [j for j in (i - 3, i + 3, i - 1, i + 1) if 0 <= j < 9 and DIST[i][j] == 1]
    for i in GOAL
]


def children(state):
    i = state.index(0)
    for j in ADJ[i]:
        x = list(state)
        x[i], x[j] = x[j], 0
        yield tuple(x)


def oracle():
    distance, queue = {GOAL: 0}, deque([GOAL])
    while queue:
        state = queue.popleft()
        for nxt in children(state):
            if nxt not in distance:
                distance[nxt] = distance[state] + 1
                queue.append(nxt)
    return distance


def h(state, kind):
    if kind == "manhattan":
        return sum(DIST[i][v] for i, v in enumerate(state) if v)
    if kind == "misplaced":
        return sum(i != v for i, v in enumerate(state) if v)
    return 0


def solve(start, kind, limit=50000):
    astar = kind in ("manhattan", "misplaced")
    order = count()
    q = [] if astar else deque()
    best = {start: 0}
    parent = {start: None}

    def push(x, depth):
        item = (depth + h(x, kind), next(order), depth, x)
        if astar:
            heappush(q, item)
        else:
            q.append(item)

    push(start, 0)
    expanded, peak, path = 0, 1, None
    while q:
        _, _, depth, state = (
            heappop(q) if astar else (q.pop() if kind == "dfs" else q.popleft())
        )
        if best[state] != depth:
            continue
        if state == GOAL:
            path = []
            while state is not None:
                path.append(state)
                state = parent[state]
            path.reverse()
            break
        if expanded == limit:
            break
        expanded += 1
        for nxt in children(state):
            if nxt not in best or (astar and depth + 1 < best[nxt]):
                best[nxt] = depth + 1
                parent[nxt] = state
                push(nxt, depth + 1)
        peak = max(peak, len(q))
    return path, expanded, peak


def main():
    distance = oracle()
    assert len(distance) == 181440 and max(distance.values()) == 31
    rng, rows = Random(4701), []
    for d in (4, 8, 12, 16, 20, 24, 28):
        for start in rng.sample([x for x in distance if distance[x] == d], 12):
            for name in ("bfs", "dfs", "misplaced", "manhattan"):
                t = perf_counter()
                path, nodes, peak = solve(start, name)
                ms = (perf_counter() - t) * 1000
                if path:
                    assert path[0] == start and path[-1] == GOAL
                    assert all(b in children(a) for a, b in zip(path, path[1:]))
                    assert name == "dfs" or len(path) - 1 == d
                rows.append(
                    dict(
                        board="".join(map(str, start)),
                        depth=d,
                        method=name,
                        moves=len(path) - 1 if path else None,
                        expanded=nodes,
                        peak_queue=peak,
                        ms=ms,
                    )
                )
    Path("results/search.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
