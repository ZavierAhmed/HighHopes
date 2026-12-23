import unittest

import numpy as np
import polars as pl
import torch

import experiment as e
import selective as f


class ParameterTests(unittest.TestCase):
    def test_connected_parameters(self):
        net = e.network()
        x = torch.ones(1, 12, 5, 4)
        total = sum(p.numel() for p in net.parameters())
        self.assertEqual(total, 3873)
        for model, expected in [("A", 801), ("B", 3873)]:
            masked = e.inputs(x, model)[0] == 0
            self.assertEqual(total - net[0].weight[:, masked].numel(), expected)


class SelectionTests(unittest.TestCase):
    def test_first_reset_and_ties(self):
        for level in (100., 1.):
            p = np.r_[np.full(336, level), -2*level, level]
            _, _, mask = f.period(p, p)
            np.testing.assert_array_equal(mask, [True, False])

    def test_current_excluded(self):
        # 34 high values give a past threshold of 5.5. Including 6 would raise it.
        p = np.r_[np.ones(302), np.full(34, 10.), 6.]
        self.assertTrue(f.period(p, p)[2][0])

    def test_loop_and_isolation(self):
        p = np.random.default_rng(42).normal(size=1438)
        y = np.ones_like(p)
        expected = [abs(p[i]) > np.quantile(abs(p[i-336:i]), .9, method="linear")
                    for i in range(336, len(p))]
        mask = f.period(p, y)[2]
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(f.period(p, -p)[2], mask)
        p[900:] *= 100
        np.testing.assert_array_equal(f.period(p, y)[2][:564], mask[:564])

    def test_hand_scores_and_pooling(self):
        first = np.array([1., -1., 0.]), np.array([2., 4., -1.]), np.array([1, 0, 0], bool)
        last = np.array([-1., 1.]), np.array([-4., 0.]), np.array([1, 1], bool)
        scores = f.score([first, last])
        row = scores["eligible"]
        self.assertEqual((row["correct"], row["incorrect"], row["excluded"]), (2, 1, 2))
        self.assertEqual(row["accuracy"], 2/3)
        self.assertEqual(row["signed"], 2/5)
        self.assertEqual(scores["selected"]["signed"], 2)
        self.assertEqual(scores["difference"], 1.6)
        self.assertEqual(row["always_up"], .2)
        self.assertEqual(row["always_down"], -.2)
        self.assertEqual(row["mae"], 11/5)
        self.assertEqual(row["zero_mae"], 11/5)
        self.assertEqual(f.average([scores, f.score([last])])["selected"]["share"], .8)
        self.assertIsNone(f.score([last])["skipped"]["signed"])
        self.assertIsNone(f.metrics(np.zeros(3), first[1], 3)["accuracy"])


class IntegrityTests(unittest.TestCase):
    def test_exact_grid_and_values(self):
        date = "2024-07-01"
        times = 1719795599999 + np.arange(1438)*1800000
        data = dict(close_ms=times, target_ms=times+1800000, actual=0., zero=0.)
        for history in ("Short", "Long"):
            for name in ("mean", "median"):
                data[f"{name}-{history}"] = 0.
            for model in "AB":
                for seed in (42, 123, 456):
                    data[f"{model}-{history}-{seed}"] = 1.
        t = pl.DataFrame(data)
        prices = np.ones(8640)
        self.assertTrue(f.checked(t.reverse(), date, prices).equals(t))
        for bad in (t[:-1], pl.concat([t, t[:1]]), pl.concat([t[:1], t[:-1]]),
                    t.drop("zero"), t.with_columns(actual=1.),
                    t.with_columns(pl.col("close_ms")+1, pl.col("target_ms")+1),
                    t.with_columns(pl.col("target_ms")-1),
                    t.with_columns(pl.lit(np.inf).alias("B-Long-456"))):
            with self.assertRaises((ValueError, AssertionError)):
                f.checked(bad, date, prices)
