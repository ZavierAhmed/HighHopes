import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

import evaluate as h


class FrozenTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        i = np.arange(-1, 1441)
        self.frame = pl.concat([
            pl.DataFrame(dict(symbol=s, open_time=1750896000000 + i * 300000,
                              open=1., close=i + 10., high=i + 12., low=1.,
                              quote_volume=2., taker_buy_quote_volume=1.))
            for s in h.SYMBOLS])
        self.stats = self.root / "stats.npz"
        np.savez(self.stats, mean=np.ones((5, 4)), std=np.full((5, 4), 3.))

    def sample(self):
        return h.batch(self.frame, h.e.RESERVED, h.END, self.stats)

    def test_grid_and_targets(self):
        x, y, t = self.sample()
        self.assertEqual(x.shape, (238, 12, 5, 4))
        self.assertEqual(t[0], 1750899599999)
        self.assertEqual(t[-1] + 1800000, 1751327999999)
        np.testing.assert_equal(np.diff(t), 1800000)
        np.testing.assert_allclose(y, 600 / np.arange(21, 1444, 6))

    def test_missing_candle(self):
        self.frame = self.frame.filter(pl.col("open_time") != h.e.RESERVED)
        with self.assertRaises(ValueError):
            self.sample()

    def test_windows_saved_normalization(self):
        before = self.stats.read_bytes()
        x, _, _ = self.sample()
        for j in (0, 1, 237):
            expected = (np.log(10 + 6*j + np.arange(12)) - 1) / 3
            np.testing.assert_allclose(x[j, :, 1, 0], expected)
        self.assertEqual(before, self.stats.read_bytes())

    def test_frozen_and_baselines(self):
        path = self.root / "A42.pt"
        torch.save(h.e.network().state_dict(), path)
        before = path.read_bytes()
        net, state = h.restore(path)
        self.assertFalse(net.training)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        flags = []
        net.register_forward_pre_hook(lambda *_: flags.append(torch.is_grad_enabled()))
        table = h.predict({"A42": (net, state)}, self.sample(), -.125)
        self.assertEqual(flags, [False])
        self.assertEqual(before, path.read_bytes())
        for k, v in net.state_dict().items():
            self.assertTrue(torch.equal(v, state[k]))
        np.testing.assert_equal(table["mean"].to_numpy(), -.125)
        np.testing.assert_equal(table["zero"].to_numpy(), 0.)

    def test_changed_hash(self):
        with patch.object(h, "OUT", self.root), patch.object(h, "hashes", side_effect=["a", "b"]):
            h.check_inputs()
            with self.assertRaises(ValueError):
                h.check_inputs()

    def test_metrics(self):
        y = np.array([0., 2., -3., 1.])
        p = np.array([1., 1., 1., 0.])
        r = h.metrics(y, p)
        self.assertEqual((r["correct"], r["incorrect"], r["excluded"]), (1, 1, 2))
        self.assertEqual((r["direction"], r["mae"], r["mse"]), (.5, 1.75, 4.75))
        self.assertEqual((r["actual"], r["predicted"]), (0., .75))
        self.assertAlmostEqual(r["spread"], np.sqrt(3)/4)
        self.assertAlmostEqual(r["rmse"], np.sqrt(4.75))
        self.assertIsNone(h.metrics(y, np.zeros(4))["direction"])
