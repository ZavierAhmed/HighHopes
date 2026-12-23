import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

import polars as pl

import archives
import historical as h
import pilot


def fixture(row, first, stop, header=True, omit=None, close=2):
    name = row["url"].split("/")[-1]
    step = h.MINUTES[row["interval"]] * 60_000
    lines = [",".join(pilot.SCHEMA)] if header else []
    lines.extend(f"{t},1,2,1,{close},3,{t+step-1},6,1,2,4,0"
                 for t in range(first, stop, step) if t != omit)
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(name[:-3] + "csv", "\n".join(lines))
    content = buf.getvalue()
    check = f"{hashlib.sha256(content).hexdigest()}  {name}\n".encode()
    return {row["url"]: content, row["url"] + ".CHECKSUM": check}


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.args = (["ETHUSDT"], "2024-02", "2024-03", "1h")
        self.row, self.first, self.stop = next(archives.entries(*self.args))
        self.files = fixture(self.row, self.first, self.stop)
        self.fetch = self.enterContext(patch("archives.fetch", side_effect=self.files.__getitem__))
        self.sleep = self.enterContext(patch("archives.sleep"))
        self.root = self.data / "historical"

    def collect(self, *args, refresh=False):
        return h.collect(self.data, *(args or self.args), refresh=refresh)

    def test_default_enumeration(self):
        items = list(archives.entries(pilot.SYMBOLS, "2022-07", "2025-07", "5m"))
        self.assertEqual(len(items), 180)
        self.assertEqual(sum((b-a)//300000 for _, a, b in items), 1578240)
        self.assertEqual(items[-1][0]["month"], "2025-06")

    def test_leap_month_and_year_rollover(self):
        months = list(archives.months("2023-12", "2024-04"))
        self.assertEqual([(b-a)//86400000 for _, a, b in months], [31, 31, 29, 31])
        self.assertTrue(all(a[2] == b[1] for a, b in zip(months, months[1:])))

    def test_range_and_symbol_guards(self):
        for args in [(["BTCUSDT"], "2025-06", "2025-08", "5m"),
                     (["BTCUSDT"], "2024-01", "2024-01", "1h"),
                     (["OTHER"], *self.args[1:])]:
            with self.assertRaises(ValueError):
                self.collect(*args)
        self.fetch.assert_not_called()

    def test_multiple_symbols_and_months(self):
        args = (["SOLUSDT", "XRPUSDT"], "2023-12", "2024-02", "30m")
        for item in archives.entries(*args):
            self.files.update(fixture(*item))
        report = self.collect(*args)
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["archives"]), 4)

    def test_cross_month(self):
        with self.assertRaisesRegex(ValueError, "Cross-month"):
            h.check_grid([20, 25], None, 10, 5)

    def test_cross_symbol(self):
        with self.assertRaisesRegex(ValueError, "Cross-symbol"):
            h.check_grid([20, 25], [20, 30], None, 5)

    def test_interruption(self):
        self.fetch.side_effect = [TimeoutError(), *reversed(self.files.values())]
        self.assertTrue(self.collect()["complete"])
        self.sleep.assert_called_once_with(1)

    def test_retry_limit_and_restart(self):
        self.fetch.side_effect = [self.files[self.row["url"] + ".CHECKSUM"], *([TimeoutError()] * 4)]
        self.assertFalse(self.collect()["complete"])
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1, 2, 4])
        self.fetch.side_effect = self.files.__getitem__
        self.assertTrue(self.collect()["complete"])
        self.assertEqual(self.fetch.call_count, 6)

    def test_corrupt_cache(self):
        self.collect()
        path = next(self.root.rglob("*.zip"))
        path.write_bytes(b"truncated")
        self.assertTrue(self.collect()["complete"])
        self.assertEqual(path.read_bytes(), self.files[self.row["url"]])
        self.assertEqual(self.fetch.call_count, 3)

    def test_checksum_mismatch(self):
        self.files[self.row["url"]] = b"wrong"
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertIn("SHA256 mismatch", report["archives"][0]["error"])
        self.assertFalse(list(self.root.rglob("*.zip")))

    def test_revision(self):
        self.collect()
        path = next(self.root.rglob("*.CHECKSUM"))
        before = path.read_bytes()
        self.files[self.row["url"] + ".CHECKSUM"] = b"a"*64 + before[64:]
        report = self.collect(refresh=True)
        self.assertFalse(report["complete"])
        self.assertIn("revision", report["archives"][0]["error"])
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(path.with_suffix(".CHECKSUM.revision").exists())
        self.assertFalse(self.collect()["complete"])
        self.files[self.row["url"] + ".CHECKSUM"] = before
        self.assertTrue(self.collect(refresh=True)["complete"])

    def test_missing_archive(self):
        self.fetch.side_effect = HTTPError("url", 404, "absent", {}, None)
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertNotIn("missing_ms", report["archives"][0])
        self.sleep.assert_not_called()

    def test_gap(self):
        self.files.update(fixture(self.row, self.first, self.stop, omit=self.first+3600000))
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertEqual(report["archives"][0]["missing_ms"], [self.first+3600000])
        self.assertFalse(list(self.root.rglob("*.parquet")))

    def test_headerless_manifest_repeat(self):
        self.files.update(fixture(self.row, self.first, self.stop, header=False))
        report = self.collect()
        self.assertTrue(report["complete"])
        r = report["archives"][0]
        self.assertEqual((r["actual"], r["expected"]), (696, 696))
        self.assertEqual((r["first_ms"], r["last_ms"]), (self.first, self.stop-3600000))
        path = next(self.root.rglob("*.parquet"))
        self.assertEqual(pl.read_parquet(path).width, 13)
        self.assertEqual(r["processed_sha256"], archives.digest(path))
        self.assertEqual(r["archive_sha256"], archives.digest(next(self.root.rglob("*.zip"))))
        self.assertEqual(report, json.loads((self.root / "manifest.json").read_text()))
        self.assertEqual(report, self.collect())
        self.assertEqual(self.fetch.call_count, 2)

    def test_taker_limit(self):
        self.collect()
        frame = pl.read_parquet(next(self.root.rglob("*.parquet")))
        for col in ["taker_buy_base_volume", "taker_buy_quote_volume"]:
            with self.assertRaisesRegex(ValueError, "Taker"):
                h.inspect(frame.with_columns(pl.lit(9.).alias(col)), self.row, self.first, self.stop, 3600000)

    def test_frozen_inputs(self):
        args = (["BTCUSDT"], "2025-06", "2025-07", "5m")
        item = next(archives.entries(*args))
        files = fixture(*item)
        self.files.update(files)
        raw = self.data / "raw"
        raw.mkdir()
        for url, content in files.items():
            (raw / url.split("/")[-1]).write_bytes(content)
        source = self.data / "um-5m-2025-06.parquet"
        pilot.read_archive(next(raw.glob("*.zip")), "BTCUSDT").write_parquet(source)
        for name in ("hh02/A42.pt", "hh03/results.json"):
            path = self.data / name
            path.parent.mkdir()
            path.write_bytes(b"frozen")
        before = {p: archives.digest(p) for p in self.data.rglob("*") if p.is_file()}
        with patch.object(h, "PILOT_SHA", archives.digest(source)):
            self.assertEqual(self.collect(*args)["archives"][0]["pilot"], "matched")
        self.assertEqual(self.fetch.call_count, 1)
        self.assertEqual(before, {p: archives.digest(p) for p in before})

    def test_rate_limit(self):
        error = HTTPError("url", 429, "slow down", {"Retry-After": "12"}, None)
        self.fetch.side_effect = [error, *reversed(self.files.values())]
        self.assertTrue(self.collect()["complete"])
        self.sleep.assert_called_once_with(12)

    def test_bad_manifest_recovery(self):
        self.collect()
        check = next(self.root.rglob("*.CHECKSUM"))
        original = check.read_bytes()
        check.write_bytes(b"truncated")
        self.assertTrue(self.collect()["complete"])
        self.assertEqual(self.fetch.call_count, 3)
        self.assertEqual(check.read_bytes(), original)

    def test_corrupt_zip_with_matching_digest(self):
        url = self.row["url"]
        self.files[url] = b"invalid ZIP"
        check = self.files[url + ".CHECKSUM"]
        self.files[url + ".CHECKSUM"] = hashlib.sha256(self.files[url]).hexdigest().encode() + check[64:]
        self.assertFalse(self.collect()["complete"])

    def test_schema_and_trade_count(self):
        name = self.row["url"].split("/")[-1]
        path = self.data / name
        for line in ("unknown,header", "1,1,1,1,1,1,1,1,0.5,1,1,0"):
            with ZipFile(path, "w") as z:
                z.writestr(path.stem + ".csv", line)
            with self.assertRaises((ValueError, pl.exceptions.PolarsError)):
                pilot.read_archive(path, "ETHUSDT", historical=True)

    def test_wrong_units(self):
        self.collect()
        frame = pl.read_parquet(next(self.root.rglob("*.parquet")))
        with self.assertRaisesRegex(ValueError, "date boundaries"):
            h.inspect(frame.with_columns(pl.col("open_time") * 1000), self.row,
                      self.first, self.stop, 3600000)

    def check_untrusted_revision(self, damaged):
        self.assertTrue(self.collect()["complete"])
        check = next(self.root.rglob("*.CHECKSUM"))
        revision = check.with_suffix(".CHECKSUM.revision")
        original = self.files.copy()
        paths = [next(self.root.rglob(pattern)) for pattern in ("*.zip", "*.parquet")]
        before = [p.read_bytes() for p in paths]
        if damaged is None:
            check.unlink()
        else:
            check.write_bytes(damaged)
        self.files.update(fixture(self.row, self.first, self.stop, close=1.5))
        report = self.collect()
        self.assertEqual((report["complete"], *(p.read_bytes() == b for p, b in zip(paths, before))),
                         (False, True, True))
        self.assertIn("cached ZIP differs", report["archives"][0]["error"])
        self.assertEqual(revision.read_bytes(), self.files[self.row["url"] + ".CHECKSUM"])
        self.assertFalse(self.collect()["complete"])
        self.files.update(original)
        self.assertTrue(self.collect(refresh=True)["complete"])
        self.assertFalse(revision.exists())
        self.assertEqual(check.read_bytes(), original[self.row["url"] + ".CHECKSUM"])
        self.assertEqual([p.read_bytes() for p in paths], before)
        self.assertEqual(self.fetch.call_count, 4)

    def test_revision_missing(self):
        self.check_untrusted_revision(None)

    def test_revision_empty(self):
        self.check_untrusted_revision(b"")

    def test_revision_malformed(self):
        self.check_untrusted_revision(b"invalid")
