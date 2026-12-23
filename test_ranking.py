import unittest

import numpy as np
import polars as pl

import ranking as r


class Ranking(unittest.TestCase):
    def test_ties_order_and_events(self):
        scores = np.array([[2, 2, 1, 2], [2, 1, 0, 0], [1, 1, 1, 1.]])
        w = r.choose(scores)
        np.testing.assert_array_equal(w[0], [1/3, 1/3, 0, 1/3])
        np.testing.assert_array_equal(w[1], [1, 0, 0, 0])
        np.testing.assert_array_equal(w[2], [.25]*4)
        order = [2, 1, 3, 0]
        np.testing.assert_array_equal(r.choose(scores[:, order]), w[:, order])
        events = np.array([[1, 0, 0, 0], [0]*4, [1]*4])
        np.testing.assert_array_equal(r.credit(w[:, None], events)[:, 0], [1/3, 0, 1])
        with self.assertRaises(ValueError):
            r.choose(scores[:, :-1])

    def test_separate_seeds(self):
        a, b = [1., 0, 0, 0], [0, .1, 0, 0]
        scores = np.array([[a, b, b, a, a]])
        result = r.summary(scores, r.choose(scores), np.array([a]))
        self.assertAlmostEqual(result["network"], 1/3)
        self.assertAlmostEqual(result["gain_pp"]["percentile"], -200/3)
        self.assertAlmostEqual(result["brier"]["network"][0], 2/3)

    def test_range(self):
        raw = np.column_stack([np.zeros(24), np.arange(24.)])
        np.testing.assert_array_equal(r.ranges(raw, 6), [5.5, 11.5])
        rank, prob, c = r.controls(np.array([-3., 0, 1, 2]), np.ones(4),
                                   np.array([0., 1., 2.]))
        np.testing.assert_array_equal(rank, [0, 1, 1])
        np.testing.assert_allclose(prob, [2/3, 3/7, 3/7])
        self.assertEqual(c, 2.25)
        np.testing.assert_array_equal(r.events(np.array([-c, c, c+.01]), c), [0, 0, 1])

    def test_calendar_and_pairing(self):
        date = r.h.DATES[0]
        t = r.grid(date)
        days = r.days(date, t, np.ones(len(t)))
        np.testing.assert_array_equal(days[:, 1], [47]+[48]*28+[47])
        days[:, 0] = 0
        days[[0, -1], 0] = 47
        draws = np.random.default_rng(707).integers(30, size=(4, 10000, 30))
        n = np.isin(draws, [0, 29]).sum((0, 2))
        expected = np.percentile(4700*n/(48*120-n), [2.5, 97.5])
        np.testing.assert_allclose(r.interval([days]*4), expected)
        for bad in (t+1, t[:-1], r.grid(r.h.DATES[1])):
            with self.assertRaises(AssertionError):
                r.days(date, bad, np.ones(len(bad)))
        with self.assertRaises(ValueError):
            r.predict(date, (r.h.DATES[1], {}), None)

    def test_misaligned_asset(self):
        d = r.h.DATES[0]
        times = r.grid(d)
        row = dict(close_ms=times, target_ms=times+6*r.h.STEP)
        for key in row:
            bad = dict(row)
            bad[key] = np.roll(row[key], 1)
            with self.assertRaises(AssertionError):
                r.rank_assets(d, [row, row, bad, row])

    def test_asset_history_and_future(self):
        date = r.h.DATES[0]
        start, split, stop = r.h.bounds(date, "Long")
        times = np.arange(start, stop, r.h.STEP)
        close = 10 + np.sin(times/1e7)
        frame = pl.DataFrame(dict(open_time=times, open=10., high=12., low=8.,
                                  close=close, quote_volume=0., taker_buy_quote_volume=0.))
        models = date, {s: r.p.network().eval().requires_grad_(False) for s in r.SEEDS}
        original = r.forecast(frame, date, models)
        alternate = frame.with_columns(close=10+(pl.col("close")-10)/2)
        other = r.forecast(alternate, date, models)
        for key in ("mean", "std", "c"):
            self.assertFalse(np.array_equal(original[key], other[key]))
        raw = np.log(close[times < split]/10)
        self.assertAlmostEqual(original["mean"][0], raw.mean())
        self.assertAlmostEqual(original["std"][0], raw.std())
        self.assertEqual(original["std"][3], 1.)
        changed = frame.clone()
        i = 300
        changed[-8640+17+6*i, "close"] = 20.
        changed[-8640+17+6*i, "high"] = 21.
        future = r.forecast(changed, date, models)
        self.assertNotEqual(original["actual"][i], future["actual"][i])
        for key in ("scores", "predictions"):
            np.testing.assert_array_equal(original[key][:i+1], future[key][:i+1])

        def choices(row):
            return r.choose(np.stack([row["scores"]]+[other["scores"]]*3, -1))

        np.testing.assert_array_equal(choices(original)[:i+1], choices(future)[:i+1])
        with self.assertRaises(AssertionError):
            r.forecast(frame.slice(1), date, models)
