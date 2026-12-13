"""Export aggregate metrics only. Keep conversations and task IDs private."""

from collections import defaultdict
import json
from math import comb
import os
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

PRICES = dict(
    input_tokens=1, output_tokens=5, cache_read_tokens=0.10, cache_write_tokens=1.25
)


def cost(run):
    return (
        sum(step[key] * price for step in run["trace"] for key, price in PRICES.items())
        / 1e6
    )


def group(rows):
    tasks = defaultdict(dict)
    for r in rows:
        trials = tasks[r["task_id"]]
        assert r["trial"] not in trials
        trials[r["trial"]] = int(r["passed"])
    assert len(tasks) == 35 and all(set(t) == {0, 1, 2} for t in tasks.values())
    return {k: sum(t.values()) for k, t in sorted(tasks.items())}


def paired(a, b):
    assert a.keys() == b.keys()
    wins = sum(a[k] > b[k] for k in a)
    losses = sum(a[k] < b[k] for k in a)
    n = wins + losses
    p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return dict(wins=wins, losses=losses, ties=len(a) - n, two_sided_p=p)


def summarize(rows):
    counts = list(group(rows).values())
    rng = np.random.default_rng(4701)
    bootstrap = rng.choice(counts, (10000, len(counts))).mean(1) / 3
    tools = [sum(s["action"] == "tool_call" for s in r["trace"]) for r in rows]
    total = sum(map(cost, rows))
    return dict(
        passed=sum(counts),
        attempts=len(rows),
        all_three=counts.count(3),
        task_bootstrap95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        calls=sum(tools),
        multi_call_runs=sum(n > 1 for n in tools),
        multi_passes_with_multiple_calls=sum(
            r["passed"] and r["kind"] == "multi" and n > 1 for r, n in zip(rows, tools)
        ),
        usd_per_run=total / len(rows),
        usd_per_success=total / sum(counts) if sum(counts) else None,
        no_recovery_prediction=mean(0.7**n for n in tools),
        by_kind={
            k: [
                sum(r["passed"] for r in rows if r["kind"] == k),
                sum(r["kind"] == k for r in rows),
            ]
            for k in sorted({r["kind"] for r in rows})
        },
        fault_exposure={
            k: [
                sum(r["passed"] for r in rows if r["faults"][k]),
                sum(bool(r["faults"][k]) for r in rows),
            ]
            for k in ("timeout", "stale", "empty")
        },
    )


def main():
    file = Path(os.getenv("COURSE") or Path(__file__).resolve().parents[1] / "data") / "hw/coding hw/C5/coms4701-project-starter.zip"
    with ZipFile(file) as z:
        runs = json.loads(z.read("coms4701-project/data/runs.json"))
    groups = {}
    for name, policy, prompt, rate in [
        ("greedy", "greedy", "baseline", 0),
        ("tuned", "greedy", "tuned", 0),
        ("react", "react", "baseline", 0),
        ("faulty", "react", "baseline", 0.3),
    ]:
        groups[name] = [
            r
            for r in runs
            if (r["policy"], r["prompt"], r["fault_rate"]) == (policy, prompt, rate)
        ]
    summary = {k: summarize(v) for k, v in groups.items()}
    summary["paired"] = {
        a + "_vs_" + b: paired(group(groups[a]), group(groups[b]))
        for a, b in [("react", "greedy"), ("tuned", "greedy"), ("react", "faulty")]
    }
    Path("results/retail.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
