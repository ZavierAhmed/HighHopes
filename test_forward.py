import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

import forward as f
import forward_data as data


class Forward(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(len(f.DATES), 6)
        for date in f.DATES:
            start, split, stop = f.h.bounds(date, "Long")
            self.assertEqual(split-start, 730*f.e.DAY)
            self.assertEqual(stop-split, 30*f.e.DAY)
        self.assertEqual(stop+f.e.DAY, 1767225600000)
        with patch("archives.request") as request:
            for date in ["2026-01-01", "2025-06-01", "2025-12-31"]:
                with self.assertRaises(ValueError):
                    data.month(date, True)
            request.assert_not_called()

    def test_refit_and_reload(self):
        date = f.DATES[-1]
        start, split, stop = f.h.bounds(date, "Long")
        t = np.arange(start, stop+f.e.DAY, f.h.STEP)
        frame = pl.DataFrame(dict(open_time=t, open=10., high=12., low=8.,
                                  close=10+np.sin(t/1e7), quote_volume=4.,
                                  taker_buy_quote_volume=1.))
        stats, x, y = f.train(frame.filter(pl.col("open_time") < split), date)
        ref, inputs, labels, v, expected = f.p.prepare(frame, date)
        for key in ref:
            np.testing.assert_array_equal(stats[key], ref[key])
        self.assertTrue(torch.equal(inputs, x) and torch.equal(y, labels))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            models = {s: f.p.network() for s in f.SEEDS}
            for s, net in models.items():
                torch.save(net.state_dict(), folder / f"{s}.pt")
            pred = f.evaluate(frame, date, stats, models, folder)
            for key in expected:
                np.testing.assert_array_equal(pred[key], expected[key])
            for s, net in models.items():
                np.testing.assert_array_equal(pred[s], net(v).softmax(1).detach().numpy())
        self.assertFalse(pred["selected"][:336].any())
        self.assertEqual(pred["target_ms"][-1], stop-1)
        daily = f.blocks(date, pred)
        np.testing.assert_array_equal(daily[:, 2], [47]+[48]*28+[47])
        pred["close_ms"][1] += 1
        with self.assertRaises(AssertionError):
            f.blocks(date, pred)

    def test_day_weights(self):
        daily = np.tile([0., 48., 48.], (30, 1))
        daily[0] = [46., 0., 46.]
        draws = np.random.default_rng(707).integers(30, size=(2, 10000, 30))
        k = (draws == 0).sum((0, 2))
        share = 46*k/(2880-2*k)
        expected = np.percentile([share, 1-share], [2.5, 97.5], axis=1).T
        np.testing.assert_allclose(f.bootstrap([daily, daily]), expected)

    def test_seed_losses(self):
        middle = np.array([[0., 1., 0.]])
        up = np.array([[0., 0., 1.]])
        t = dict(y=np.array([2]), frequency=up, bins=middle,
                 **{"42": middle, "123": up, "456": up})
        result = f.scores([t])
        np.testing.assert_allclose(result["gain"], [2/3, 2/3])
        self.assertEqual(result["zero"], 1)

    def test_development_replay(self):
        runs = sorted(f.p.ROOT.glob("run-*/scores.json"))
        if not runs:
            self.skipTest("Optional HH-07 local artifacts absent")
        for path in runs:
            tables = {}
            for date in f.h.DATES:
                with np.load(path.parent / date / "predictions.npz") as saved:
                    tables[date] = dict(saved)
            report = f.report(tables)
            saved = json.loads(path.read_text())
            for group in ("all", "selected"):
                for date, result in saved[group].items():
                    actual = report[group][date]
                    self.assertEqual(actual["n"], result["n"])
                    for key, row in result["rows"].items():
                        for metric in ("direction", "size", "brier"):
                            self.assertEqual(actual["rows"][key][metric], row[metric])
            pooled = report["all"]["pooled"]
            self.assertAlmostEqual(pooled["rows"]["frequency"]["brier"], .5203393, 7)
            self.assertAlmostEqual(pooled["gain"][0], .000627326731)
