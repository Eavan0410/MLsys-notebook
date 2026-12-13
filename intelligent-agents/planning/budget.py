from pathlib import Path
import json
from game import play


def main():
    rows = {}
    for cap in (4, 64, 128, 256, 512):
        games = [play(seed, mode="mean", budget=cap)[0] for seed in range(100, 120)]
        assert all(g["leaves"] <= cap * g["turns"] for g in games)
        rows[cap] = games
        print(cap, sum(g["score"] for g in games) / len(games), flush=True)
    Path("results/budget.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
