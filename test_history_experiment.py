from datetime import UTC, datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

import history_experiment as h


class DatasetTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for row, start, stop in h.archives.entries(h.SYMBOLS, "2022-07", "2025-07", "5m"):
            n = (stop-start)//h.STEP
            row.update(actual=n, expected=n, status="verified", first_ms=start,
                       last_ms=stop-h.STEP, missing_ms=[], duplicates=0, processed_sha256="bad")
            rows.append(row)
        self.report = dict(complete=True, archives=rows)

    def test_complete_and_pinned(self):
        content = json.dumps(self.report).encode()
        with self.assertRaisesRegex(ValueError, "Manifest SHA"):
            h.manifest(content)
        with patch.object(h, "SHA", h.sha256(content).hexdigest()):
            self.assertEqual(len(h.manifest(content)), 180)
            root = Path(self.enterContext(TemporaryDirectory(dir=".")))
            (root / "manifest.json").write_bytes(content)
            folder = root / "processed"
            folder.mkdir()
            with self.assertRaisesRegex(ValueError, "missing"):
                h.load(root)
            for name in h.manifest(content):
                (folder / name).touch()
            with self.assertRaisesRegex(ValueError, "Partition SHA"):
                h.load(root)
            (folder / "extra.parquet").touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                h.load(root)

    def test_partial_or_wrong(self):
        for key, value in [("symbol", "BAD"), ("interval", "1m"), ("status", "failed")]:
            with patch.dict(self.report["archives"][0], {key: value}):
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    h.manifest(json.dumps(self.report).encode())
        for report in [dict(self.report, complete=False),
                       dict(self.report, archives=self.report["archives"][:-1])]:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                h.manifest(json.dumps(report).encode())


class WalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.date = h.DATES[0]
        cls.start, cls.split, cls.stop = h.bounds(cls.date, "Short")
        i = np.arange(-1, 50*288+1)
        cls.frame = pl.concat([
            pl.DataFrame(dict(symbol=s, open_time=cls.start+i*h.STEP, open=1.,
                              close=i+10., high=i+11., low=1., quote_volume=0.,
                              taker_buy_quote_volume=0.)) for s in h.SYMBOLS])

    def test_windows(self):
        ends = ["2024-07-31", "2024-10-31", "2025-01-31", "2025-05-01"]
        for date, end in zip(h.DATES, ends, strict=True):
            for history, days, n in [("Short", 20, 5743), ("Long", 730, 210223)]:
                a, b, c = h.bounds(date, history)
                self.assertEqual(datetime.fromtimestamp(c/1000, UTC).date().isoformat(), end)
                self.assertEqual((c-b, b-a), (30*86400000, days*86400000))
                self.assertEqual((b-a)//300000-17, n)
                self.assertEqual(len(range(b+11*300000, c-6*300000, 1800000)), 1438)

    def test_long_samples(self):
        a, b, _ = h.bounds(self.date, "Long")
        times = np.arange(a, b, 300000)
        part = times, np.ones((len(times), 1)), np.arange(len(times))+1.
        _, y, stamps = h.checked(part, dict(mean=0., std=1.), 1, 210223)
        self.assertEqual((len(y), stamps[-1]+1800000), (210223, b-1))

    def test_normalization_targets_and_isolation(self):
        stats, train, test = h.prepare(self.frame, self.date, "Short")
        raw = np.log(np.arange(10., 5770.))
        self.assertAlmostEqual(stats["mean"][1, 0], raw.mean())
        self.assertAlmostEqual(stats["std"][1, 0], raw.std())
        self.assertEqual(stats["std"][1, 3], 1.)
        self.assertEqual((len(train[1]), len(test[1])), (5743, 1438))
        self.assertEqual(train[2][-1]+1800000, self.split-1)
        self.assertEqual(test[2][0], self.split+3600000-1)
        self.assertEqual(test[2][-1]+1800000, self.stop-1)
        self.assertAlmostEqual(test[1][0], 100*(5787/5781-1))
        for when in [self.start-h.STEP, self.split+17*h.STEP, self.stop]:
            changed = self.frame.with_columns(
                pl.when(pl.col("open_time") == when).then(2.)
                .otherwise(pl.col("close")).alias("close"))
            other, again, future = h.prepare(changed, self.date, "Short")
            for k in stats:
                np.testing.assert_equal(stats[k], other[k])
            for x, y in zip(train, again):
                np.testing.assert_array_equal(x, y)
            self.assertTrue(torch.equal(test[0][0], future[0][0]))
            self.assertEqual(test[1][0] != future[1][0], when == self.split+17*h.STEP)

    def test_paired_initialization_mask_reload(self):
        x = torch.ones(65, 12, 5, 4)
        a = h.e.inputs(x, "A")
        self.assertEqual(a.sum(), 65*48)
        self.assertEqual(h.e.inputs(x, "B").sum(), 65*240)
        y = torch.zeros(65)
        first, run = h.fit(a, y, 123)
        second, repeat = h.fit(a, y, 123)
        self.assertEqual(run["updates"], 60)
        self.assertEqual(run["losses"], repeat["losses"])
        with TemporaryDirectory(dir=".") as tmp:
            p = h.e.save_verify(first, a, Path(tmp)/"net.pt")
            np.testing.assert_equal(p, second(a).detach().flatten().numpy())

    def test_baselines_and_pooled_metrics(self):
        for history in h.DAYS:
            pred = h.constants(np.array([-1., 1., 6.]), history, 4)
            np.testing.assert_equal(pred["mean-"+history], np.full(4, 2.))
            np.testing.assert_equal(pred["median-"+history], np.ones(4))
        y = np.array([1., -1., 3., -3.])
        data = dict(close_ms=np.arange(4), target_ms=np.arange(4)+6, actual=y, zero=y*0)
        for history in h.DAYS:
            data.update(h.constants(y, history, 4))
        for m in h.MODELS:
            for i, s in enumerate(h.e.SEEDS):
                data[f"{m}-{s}"] = y*(i+2)
        table = pl.DataFrame(data)
        result = h.scores(pl.concat([table[:2], table[2:]]))
        rows = result["metrics"]
        self.assertEqual(rows["zero"]["excluded"], 4)
        self.assertAlmostEqual(rows["A-Long-42"]["rmse"], np.sqrt(5))
        self.assertEqual(rows["A-Long-mean"]["mae"], 4.)
        self.assertAlmostEqual(rows["A-Long-sd"]["mae"], np.std([2, 4, 6]))
        self.assertEqual(result["mae_change_pct"]["B-Long-mean"]["zero"], 100.)

    def test_serializable_summary(self):
        n = 1438
        tables = {}
        for i, date in enumerate(h.DATES):
            y = np.full(n, i+1.)
            data = dict(close_ms=np.arange(n)+i*n, target_ms=np.arange(n)+i*n+6,
                        actual=y, zero=y*0)
            for history in h.DAYS:
                data.update(h.constants(np.zeros(3), history, n))
            for model in h.MODELS:
                for seed in h.e.SEEDS:
                    data[f"{model}-{seed}"] = y*0.5
            tables[date] = pl.DataFrame(data)
        result = json.loads(json.dumps(h.summary(tables), allow_nan=False))
        self.assertEqual(set(result["periods_beating_zero"].values()), {4})
        self.assertEqual(result["aggregate"]["metrics"]["B-Long-mean"]["mae"], 1.25)
        with self.assertRaisesRegex(ValueError, "combined grid"):
            h.summary(dict(list(tables.items())[:3]))
