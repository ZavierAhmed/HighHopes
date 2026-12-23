import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch

import probabilities as p


class Probabilities(unittest.TestCase):
    def test_threshold_and_ties(self):
        r = np.arange(-4., 5.)
        stats = p.controls(r, abs(r))
        self.assertEqual(stats["c"], 3)
        np.testing.assert_array_equal(p.labels(np.array([-100, -3, 3, 100]), stats["c"]),
                                      [0, 1, 1, 2])

    def test_right_bins_and_smoothing(self):
        stats = p.controls(np.array([-3., 0, 1, 2]), np.ones(4))
        np.testing.assert_array_equal(stats["edges"], np.ones(9))
        np.testing.assert_allclose(stats["bins"][0], [1/3]*3)
        np.testing.assert_allclose(stats["bins"][9], [2/7, 4/7, 1/7])
        np.testing.assert_array_equal(stats["frequency"], [.25, .75, 0])

    def test_boundaries_features_and_future(self):
        start, split, stop = p.h.bounds("2024-07-01", "Long")
        times = np.arange(start, stop, p.h.STEP)
        close = 10 + np.sin(np.arange(len(times))*.01)
        frame = pl.DataFrame(dict(open_time=times, open=10., high=13., low=9.,
                                  close=close, quote_volume=8., taker_buy_quote_volume=6.))
        stats, x, y, v, pred = p.prepare(frame, "2024-07-01")
        self.assertEqual(x.shape, (210223, 48))
        self.assertEqual(v.shape, (1438, 48))
        self.assertEqual(pred["close_ms"][0], split+12*p.h.STEP-1)
        self.assertEqual(pred["target_ms"][-1], stop-1)
        train = close[:-8640]
        r = 100*(train[17:]/train[11:-6]-1)
        self.assertEqual(stats["c"], np.quantile(abs(r), .75))
        np.testing.assert_array_equal(y.numpy(), p.labels(r, stats["c"]))
        raw = np.log(close[-8640:-8628]/10)
        expected = np.column_stack([raw, *[np.full(12, z) for z in
                                           (np.log(13/9), np.log1p(8.), .5)]])
        np.testing.assert_allclose(v[0].view(12, 4).numpy(),
                                   (expected-stats["mean"])/stats["std"], rtol=1e-6)
        self.assertAlmostEqual(pred["activity"][0], abs(raw).mean())
        i = 400
        changed = frame.clone()
        changed[-8640+17+6*i, "close"] = 13.
        other, _, _, inputs, future = p.prepare(changed, "2024-07-01")
        for k in stats:
            np.testing.assert_array_equal(stats[k], other[k])
        self.assertTrue(torch.equal(inputs[:i+1], v[:i+1]))
        self.assertNotEqual(pred["y"][i], future["y"][i])
        np.testing.assert_array_equal(p.selection(pred["activity"])[:i+1],
                                      p.selection(future["activity"])[:i+1])

    def test_selection(self):
        a = np.ones(338)
        a[-1] = 2
        np.testing.assert_array_equal(np.flatnonzero(p.selection(a)), [337])

    def test_scores(self):
        scores = p.metrics(np.array([2]), np.array([[.2, .3, .5]]))
        self.assertAlmostEqual(scores["direction"], .49)
        self.assertAlmostEqual(scores["size"], .09)
        self.assertAlmostEqual(scores["brier"], .38)
        with self.assertRaises(AssertionError):
            p.metrics(np.array([0]), np.ones((1, 3)))

    def test_pool_rows_before_seeds(self):
        def part(n, label):
            a = np.tile([0., 1., 0.], (n, 1))
            return dict(y=np.full(n, label), frequency=a, bins=a,
                        **{"42": a, "123": a, "456": np.tile([0., 0., 1.], (n, 1))})
        rows = p.score([part(1, 2), part(3, 1)], False)["rows"]
        self.assertEqual(rows["42"]["direction"], .25)
        self.assertAlmostEqual(rows["mean"]["direction"], 1.25/3)

    def test_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            net = p.network()
            x = torch.randn(5, 48)
            prob = p.checkpoint(net, x, Path(tmp)/"model.pt")
            np.testing.assert_array_equal(prob, net(x).softmax(1).detach().numpy())
            np.testing.assert_allclose(prob.sum(1), 1, atol=2e-7)
