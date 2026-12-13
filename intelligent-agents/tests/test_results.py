import json
from pathlib import Path
import unittest
import statistics


def read(key):
    return json.loads(
        (Path(__file__).resolve().parents[1] / "results" / f"{key}.json").read_text()
    )


class SnapshotChecks(unittest.TestCase):
    def test_copy_counts(self):
        runs = read("copy")
        self.assertEqual(
            {(r["seed"], r["longest"]) for r in runs},
            {(4701, 10), (4702, 10), (4703, 10), (4701, 12)},
        )
        for run in runs:
            for r in run["rows"]:
                self.assertEqual(r["tokens"], r["n"] * (1 + r["length"]))
                self.assertEqual(r["greedy_hits"], sum(r["position_hits"]))
                self.assertLessEqual(r["exact"], min(r["position_hits"]))

    def test_vision_counts(self):
        data = read("vision")
        for m in data["models"].values():
            self.assertEqual([c["epoch"] for c in m["checkpoints"]], [8, 24])
            self.assertEqual(len(m["online_train"]), 24)
            self.assertEqual(sum(map(sum, m["confusion"])), data["test"])
            self.assertEqual(
                sum(row[i] for i, row in enumerate(m["confusion"])),
                m["checkpoints"][-1]["test_correct"],
            )

    def test_decisions(self):
        rows = read("diagnostic")["decisions"]
        self.assertEqual({r["seed"] for r in rows}, set(range(300, 320)))
        for r in rows:
            self.assertTrue(
                all(
                    score <= r["best"]
                    and score + r["immediate"][k] <= r["best_with_move"]
                    for k, score in r["chosen"].items()
                )
            )

    def test_holdout(self):
        data = read("holdout")
        one, two = data["scaled_mean"], data["hand_mean"]
        self.assertEqual([r["seed"] for r in one], [r["seed"] for r in two])
        self.assertAlmostEqual(
            statistics.mean(x["score"] - y["score"] for x, y in zip(one, two)),
            data["scaled_minus_hand"]["mean"],
        )

    def test_nonlinear_scores(self):
        data = read("models")
        summary = read("comparison")
        self.assertEqual((data["train"], data["test"]), (37878, 12034))
        self.assertEqual(len(data["runs"]), 6)
        for key, r in data["runs"].items():
            for d in ["1", "2"]:
                self.assertEqual([x["seed"] for x in r[d]], list(range(200, 220)))
                self.assertAlmostEqual(
                    statistics.mean(x["score"] for x in r[d]), summary[key][d]["mean"]
                )
                self.assertTrue(all(0 <= x["ties"] <= x["turns"] <= 2000 for x in r[d]))
            if "mlp" not in key:
                self.assertEqual(
                    [x["seed"] for x in r["hand_tie"]], list(range(200, 220))
                )
                self.assertAlmostEqual(
                    statistics.mean(x["score"] for x in r["hand_tie"]),
                    summary[key]["hand_tie"]["mean"],
                )

    def test_actions(self):
        data = read("retail")
        for name in ("greedy", "tuned", "react", "faulty"):
            r = data[name]
            self.assertEqual(sum(x[0] for x in r["by_kind"].values()), r["passed"])
            self.assertLessEqual(
                r["multi_passes_with_multiple_calls"], r["by_kind"]["multi"][0]
            )
            self.assertLessEqual(r["multi_call_runs"] * 2, r["calls"])
        self.assertEqual(data["greedy"]["multi_call_runs"], 0)
