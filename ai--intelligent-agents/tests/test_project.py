import unittest
from agents.loop import run, Pickup
import torch
from torch.nn.functional import scaled_dot_product_attention
from search.puzzle import GOAL, children, h, solve
from planning.game import merge, moves, play, choose, HAND
from agents.evaluate import paired, cost
from transformer.copy_task import Copier, attention, batch
from perception.bench import classifier


class CourseChecks(unittest.TestCase):
    def test_distances(self):
        self.assertEqual(h(GOAL, "manhattan"), 0)
        start = (1, 4, 2, 3, 0, 5, 6, 7, 8)
        for method in ("bfs", "misplaced", "manhattan"):
            path, _, _ = solve(start, method)
            self.assertEqual(len(path), 3)
            self.assertIn(path[1], list(children(path[0])))
            self.assertIsNone(solve(start, method, 1)[0])

    def test_moves(self):
        self.assertEqual(merge((2, 2, 4, 0)), ((4, 4, 0, 0), 4))
        self.assertEqual(merge((4, 4, 4, 4)), ((8, 8, 0, 0), 16))
        board = (2, 2, 0, 0) + (0,) * 12
        self.assertTrue(all(sum(b) == sum(board) for b, _ in moves(board)))
        self.assertFalse(moves((2, 4, 2, 4, 4, 2, 4, 2) * 2))

    def test_fallback(self):
        options = moves((2, 2, 0, 0) + (0,) * 12)
        shallow = choose(options, HAND, "greedy")[0]
        self.assertEqual(choose(options, HAND, "mean", 4), (shallow, 4, False))
        self.assertEqual(
            play(100, limit=30)[1], play(100, limit=30, mode="mean", budget=4)[1]
        )

    def test_feedback(self):
        self.assertFalse(run("south", False)[1])
        self.assertTrue(run("south", faults=(1,))[1])
        self.assertFalse(run("south", faults=(1,), budget=3)[1])
        env = Pickup()
        self.assertEqual(env.call(("change", "south", 0)), "stale")
        self.assertEqual(env.location, "north")

    def test_attention(self):
        for mask in (False, True):
            args = [
                torch.randn(2, 3, 5, 8, dtype=torch.double, requires_grad=True)
                for _ in range(3)
            ]
            actual = attention(*args, causal=mask)
            ref = scaled_dot_product_attention(*args, is_causal=mask)
            torch.testing.assert_close(actual, ref)
            for x, y in zip(
                torch.autograd.grad(actual.sum(), args),
                torch.autograd.grad(ref.sum(), args),
            ):
                torch.testing.assert_close(x, y)

    def test_no_future(self):
        model = Copier().eval()
        x = batch(3, 6, torch.Generator().manual_seed(1))
        mem = model.encode(x)
        other = x.clone()
        other[:, 4:] = 0
        torch.testing.assert_close(
            model.decode(x, mem)[:, :4], model.decode(other, mem)[:, :4]
        )

    def test_vision(self):
        for name in ("MLP", "CNN"):
            self.assertEqual(
                classifier(name, 24)(torch.zeros(3, 1, 28, 28)).shape, (3, 24)
            )

    def test_eval(self):
        self.assertEqual(paired({"x": 2}, {"x": 2})["two_sided_p"], 1)
        self.assertEqual(paired(dict(a=3, b=3), dict(a=0, b=1))["two_sided_p"], 0.5)
        self.assertAlmostEqual(
            cost(
                dict(
                    trace=[
                        dict(
                            input_tokens=1,
                            output_tokens=1,
                            cache_read_tokens=1,
                            cache_write_tokens=1,
                        )
                    ]
                )
            ),
            7.35e-6,
        )


if __name__ == "__main__":
    unittest.main()
