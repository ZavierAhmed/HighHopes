import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

import pilot


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        times = pl.Series(range(pilot.START, pilot.END, pilot.STEP))
        cls.frame = pl.DataFrame(dict(
            symbol="TEST", open_time=times, close_time=times + pilot.STEP - 1,
            open=2., high=3., low=1., close=2., trades=1, volume=1.,
            quote_volume=2., taker_buy_base_volume=0., taker_buy_quote_volume=0.,
        ))

    def test_complete_month(self):
        self.assertIn("rows=8640 missing=0 duplicates=0", pilot.validate(self.frame, "TEST"))

    def test_missing_and_duplicate_with_unchanged_count(self):
        bad = pl.concat([self.frame[:2], self.frame[1:2], self.frame[3:]])
        with self.assertRaisesRegex(ValueError, "missing=1 duplicates=1"):
            pilot.validate(bad, "TEST")

    def test_boundaries(self):
        for bad in (self.frame[1:], self.frame[:-1]):
            with self.assertRaisesRegex(ValueError, "date boundaries"):
                pilot.validate(bad, "TEST")

    def test_invalid_values(self):
        for column, value, reason in [
            ("open_time", pilot.START + 1, "open interval"),
            ("close_time", pilot.START + pilot.STEP, "close interval"),
            ("open", 0., "price"), ("high", 1., "OHLC"), ("low", 3., "OHLC"),
            ("close", None, "null"), ("volume", float("nan"), "non-finite"),
            ("quote_volume", float("inf"), "non-finite"),
            ("taker_buy_base_volume", -1., "volume"),
            ("taker_buy_quote_volume", -1., "volume"), ("trades", -1, "trades"),
        ]:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, reason):
                bad = self.frame.clone()
                bad[1, column] = value
                pilot.validate(bad, "TEST")


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.content = b"test archive bytes"
        digest = hashlib.sha256(self.content).hexdigest()
        self.check = f"{digest}  TEST-5m-2025-06.zip\n".encode()

    @patch("pilot.fetch")
    def test_cache_reverified(self, fetch):
        fetch.side_effect = [self.check, self.content, self.content]
        path = pilot.archive("TEST", self.folder)
        pilot.archive("TEST", self.folder)
        self.assertEqual(fetch.call_count, 2)
        path.write_bytes(b"corrupt")
        pilot.archive("TEST", self.folder)
        self.assertEqual(path.read_bytes(), self.content)
        self.assertEqual(fetch.call_count, 3)

    @patch("pilot.fetch")
    def test_corrupt_download_rejected(self, fetch):
        fetch.side_effect = [self.check, b"bad"]
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            pilot.archive("TEST", self.folder)
        self.assertFalse(list(self.folder.glob("*.zip")))

    @patch("pilot.fetch")
    def test_wrong_filename_rejected(self, fetch):
        fetch.return_value = self.check.replace(b"TEST", b"OTHER")
        with self.assertRaisesRegex(ValueError, "manifest"):
            pilot.archive("TEST", self.folder)
