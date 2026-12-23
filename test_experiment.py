import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import polars as pl
import torch

import experiment as e


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        i = np.arange(8640)
        cls.frame = pl.concat([
            pl.DataFrame(dict(symbol=s, open_time=e.START + i * e.STEP,
                              open=1., close=i + 10. + j, high=i + 20., low=1.,
                              quote_volume=i * 4., taker_buy_quote_volume=i * 3.))
            for j, s in enumerate(e.SYMBOLS)
        ])

    def setUp(self):
        folder = TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_alignment(self):
        _, raw, _ = e.partition(self.frame, e.START, e.VAL)
        np.testing.assert_allclose(raw[1, :, 0], np.log(np.arange(11, 16)))
        np.testing.assert_allclose(raw[1, 0], [np.log(11), np.log(21), np.log(5), .5])
        self.assertFalse(raw[0, :, 3].any())
        bad = self.frame.clone()
        bad[8641, "open_time"] = e.START
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            e.partition(bad, e.START, e.VAL)

    def test_window_target_causality(self):
        def build(frame):
            return e.samples(e.partition(frame, e.VAL, e.RESERVED), 0., 1., 6)
        x, y, _ = build(self.frame)
        np.testing.assert_allclose(x[1, :, 1, 0], np.log(5777 + np.arange(12)))
        self.assertAlmostEqual(y[0], 100 * (5788 / 5782 - 1))
        changed = self.frame.with_columns(
            pl.when(pl.col("open_time") >= e.VAL + 12 * e.STEP)
            .then(2.).otherwise(pl.col("close")).alias("close"))
        xx, yy, _ = build(changed)
        self.assertTrue(torch.equal(x[0], xx[0]))
        self.assertFalse(torch.equal(x[1], xx[1]))
        self.assertNotEqual(y[0], yy[0])

    def test_boundaries_and_reserved_isolation(self):
        full = e.prepare(self.frame, self.path / "a.npz")
        short = e.prepare(self.frame.filter(pl.col("open_time") < e.RESERVED),
                          self.path / "b.npz")
        for part, other, start, end, stride, n in zip(
                full, short, [e.START, e.VAL], [e.VAL, e.RESERVED], [1, 6], [5743, 238]):
            for x, z in zip(part, other):
                np.testing.assert_array_equal(x, z)
            times = part[2]
            self.assertEqual(len(times), n)
            self.assertEqual(times[0], start + 12 * e.STEP - 1)
            self.assertLess(times[-1] + 6 * e.STEP, end)
            self.assertTrue((np.diff(times) == stride * e.STEP).all())
        with self.assertRaises(ValueError):
            e.partition(self.frame, e.VAL, e.RESERVED + e.STEP)

    def test_training_only(self):
        path = self.path / "stats.npz"
        _, (v, _, _) = e.prepare(self.frame, path)
        x = np.log(np.arange(10., 5770.))
        with np.load(path) as stats:
            self.assertAlmostEqual(stats["mean"][0, 0], x.mean())
            self.assertAlmostEqual(stats["std"][0, 0], x.std())
        self.assertAlmostEqual(v[0, 0, 0, 0].item(), (np.log(5770) - x.mean()) / x.std(), 6)

    def test_mask_and_network(self):
        x = torch.ones(3, 12, 5, 4)
        a = e.inputs(x, "A")
        self.assertEqual(a.shape, (3, 240))
        self.assertEqual(a.sum(), 144)
        self.assertTrue(a.reshape_as(x)[:, :, 1].all())
        self.assertTrue(e.inputs(x, "B").all())
        net = e.network()
        self.assertEqual(net(a).shape, (3, 1))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 3873)

    def test_determinism_and_reload(self):
        x = torch.arange(130 * 240).reshape(130, 240).float() / 31000
        a, losses = e.train(x, x[:, 0], 42, 2)
        b, again = e.train(x, x[:, 0], 42, 2)
        self.assertEqual(losses, again)
        p = e.save_verify(a, x, self.path / "net.pt")
        np.testing.assert_array_equal(p, b(x).detach().flatten().numpy())

    def test_baselines_and_direction(self):
        p = e.baselines(np.array([-1., 3.]), 3)
        y = np.array([0., 2., -3.])
        self.assertIsNone(e.metrics(y, p["zero"])["direction"])
        r = e.metrics(y, p["mean"])
        self.assertEqual((r["mae"], r["mse"], r["direction"], r["excluded"]), (2, 6, .5, 1))


if __name__ == "__main__":
    unittest.main()
