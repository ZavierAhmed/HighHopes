from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

import relative as q


class Relative(unittest.TestCase):
    def test_signed_pairs_and_ties(self):
        y = np.array([[-1., -2., -2., -4.]])
        np.testing.assert_array_equal(q.differences(y), [[1, 1, 3, 0, 2, 2]])
        self.assertAlmostEqual(q.credit(q.differences(y), y)[0], 5.5/6)
        self.assertAlmostEqual(q.credit(q.differences(-y), y)[0], .5/6)
        self.assertEqual(q.credit(np.zeros((1, 6)), y)[0], .5)
        self.assertEqual(q.credit(np.ones((1, 6)), np.zeros_like(y))[0], .5)
        scores = np.array([[2., 2., -3., -3.]])
        self.assertEqual(q.spread(scores, y)[0], 1.5)
        self.assertEqual(q.spread(scores*0, y)[0], 0)
        order = [3, 1, 0, 2]
        np.testing.assert_array_equal(q.credit(q.differences(scores[:, order]), y[:, order]),
                                      q.credit(q.differences(scores), y))

    def test_training_preferences(self):
        y = np.array([[-1., -2., -2., -4.], [-3., -2., -1., -4.]])
        labels, majority = q.preferences(y)
        np.testing.assert_array_equal(labels[0].numpy(), [1, 1, 1, .5, 1, 1])
        np.testing.assert_array_equal(majority, [0, 0, 1, -1, 1, 1])
        flipped, _ = q.preferences(y[:, [1, 0, 2, 3]])
        torch.testing.assert_close(flipped[:, 0], 1-labels[:, 0])

    def test_shared_models(self):
        x = torch.randn(8, 4, 48)
        for name, count in zip(q.MODELS, (48, 800)):
            net = q.model(name)
            self.assertEqual(sum(v.numel() for v in net.parameters()), count)
            self.assertIsNone((net if name == "linear" else net[-1]).bias)
            scores = net(x).squeeze(-1)
            self.assertEqual(q.differences(scores).shape, (8, 6))
            torch.testing.assert_close(net(x.flip(1)), net(x).flip(1))
            same = net(x[:, :1].expand_as(x)).squeeze(-1)
            self.assertTrue(torch.all(q.differences(same) == 0))
            torch.testing.assert_close(q.differences(scores)[:, 0], scores[:, 0]-scores[:, 1])

    def test_boundaries_history_and_mutation(self):
        start, split, stop = q.r.BOUNDS[q.h.DATES[0]]
        t = np.arange(start, stop, q.h.STEP)
        frames = [pl.DataFrame(dict(open_time=t, open=10., high=16., low=5.,
                  close=10+(i+1)*np.sin(t/1e7), quote_volume=float(i),
                  taker_buy_quote_volume=0.)) for i in range(4)]
        x, stats, train = q.partition(frames, start, split, 35038)
        v, _, test = q.partition(frames, split, stop, 1438, stats)
        self.assertEqual(x.shape, (35038, 4, 48))
        self.assertEqual(v.shape, (1438, 4, 48))
        for a, b, rows in [(start, split, train), (split, stop, test)]:
            self.assertEqual(rows["close_ms"][0], a+3600000-1)
            self.assertEqual(rows["close_ms"][-1], b-1800000-1)
            self.assertEqual(rows["target_ms"][-1], b-1)
        for i, frame in enumerate(frames):
            raw = np.log(frame["close"].to_numpy()[:-8640]/10)
            self.assertAlmostEqual(stats["mean"][i, 0], raw.mean())
            self.assertAlmostEqual(stats["std"][i, 0], raw.std())
            self.assertEqual(stats["std"][i, 2], 1.)
            self.assertAlmostEqual(test["hour"][0, i], 100*(frame[-8640+11, "close"]/10-1))
        np.testing.assert_array_equal(v[0, 0, 3::4].numpy(), np.zeros(12))
        frames[1][-8640+17, "close"] = 15.
        first, other, _ = q.partition(frames, start, split, 35038)
        changed, _, later = q.partition(frames, split, stop, 1438, other)
        self.assertTrue(torch.equal(first, x))
        self.assertTrue(torch.equal(changed[0], v[0]))
        self.assertNotEqual(test["actual"][0, 1], later["actual"][0, 1])
        self.assertFalse(torch.equal(changed[1], v[1]))
        frames[2][-1, "open_time"] = stop
        with self.assertRaises(AssertionError):
            q.partition(frames, split, stop, 1438, stats)

    def test_paired_report_and_bootstrap(self):
        tables = {}
        for date in q.h.DATES:
            times = q.r.grid(date)
            actual = np.tile(np.arange(4.), (len(times), 1))
            scores = np.stack([actual, actual, -10*actual], axis=1)
            scores[:47] *= -1
            tables[date] = dict(close_ms=times, actual=actual, hour=actual,
                                majority=np.zeros((len(times), 6)), network=scores,
                                linear=np.zeros_like(scores))
        result = q.report(tables)
        pooled = result["groups"]["pooled"]
        self.assertAlmostEqual(pooled["mean"]["accuracy"]["network"], (2-47/1438)/3)
        self.assertAlmostEqual(pooled["seeds"]["456"]["accuracy"]["network"], 47/1438)
        self.assertAlmostEqual(pooled["mean"]["spread_pp"]["network"], 1-94/1438)
        draws = np.random.default_rng(707).integers(30, size=(4, 10000, 30))
        n = (draws == 0).sum((0, 2))
        counts = 120*48-n-(draws == 29).sum((0, 2))
        expected = np.percentile((1-2*47*n/counts)*100/6, [2.5, 97.5])
        for key in ("linear", "equal"):
            np.testing.assert_allclose(result["interval_pp"][key], expected)
        self.assertFalse(result["promising"])
        self.assertEqual(result["wins"], 4)

    def test_tail_and_reloads(self):
        x = torch.randn(65, 4, 48)
        labels = torch.full((65, 6), .5)
        with TemporaryDirectory() as tmp, patch.object(q.e, "EPOCHS", 1):
            for name in q.MODELS:
                net, losses = q.fit(name, 42, x, labels)
                self.assertEqual(len(losses), 1)
                scores = q.reload_scores(net, name, Path(tmp)/"synthetic.pt", x)
                self.assertEqual(scores.shape, (65, 4))
                other, _ = q.fit(name, 42, x, labels)
                np.testing.assert_array_equal(scores, other(x).squeeze(-1).detach().numpy())
