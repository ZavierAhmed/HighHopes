"""Collect and validate monthly USD-M candles without modifying pilot inputs."""
import argparse
from collections import Counter
from http.client import IncompleteRead
import json
import resource
from time import perf_counter
from zipfile import BadZipFile
import zlib

import polars as pl

from archives import digest, entries, obtain
from pilot import DATA, SYMBOLS, read_archive, save, validate

MINUTES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60}
PILOT_SHA = "d71debd333cb92a452d5d2b91c2d682c02779f618cb1be9fd78d6fd4144e7fab"


def compare_pilot(data, frame, row):
    source = data / "um-5m-2025-06.parquet"
    if not source.exists():
        return "unavailable"
    if digest(source) != PILOT_SHA:
        raise ValueError("HH-01 SHA256 mismatch")
    original = pl.read_parquet(source).filter(pl.col("symbol") == row["symbol"])
    if not original.equals(frame.drop("ignore")):
        raise ValueError("June records differ from HH-01")
    return "matched"


def inspect(frame, row, first, stop, step):
    times = frame["open_time"].to_list()
    seen = set(times)
    missing = sorted(set(range(first, stop, step)) - seen)
    row.update(actual=len(times), first_ms=times[0] if times else None,
               last_ms=times[-1] if times else None, missing_ms=missing,
               duplicates=len(times) - len(seen))
    validate(frame, row["symbol"], first, stop, step)
    if not frame["ignore"].cast(pl.Float64).is_finite().all():
        raise ValueError("Non-finite ignore field")
    if (frame["taker_buy_base_volume"] > frame["volume"]).any() or (
            frame["taker_buy_quote_volume"] > frame["quote_volume"]).any():
        raise ValueError("Taker purchases exceed volume")
    return times


def check_grid(times, reference, previous, step):
    if reference is not None and times != reference:
        raise ValueError("Cross-symbol misalignment")
    if previous is not None and previous + step != times[0]:
        raise ValueError("Cross-month discontinuity")


def write_partition(frame, path):
    temp = path.with_suffix(".parquet.part")
    frame.write_parquet(temp)
    if not frame.equals(pl.read_parquet(temp)):
        raise ValueError("Parquet round trip failed")
    temp.replace(path)
    return digest(path)


def collect(data, symbols, start, end, interval, refresh=False):
    step = MINUTES[interval] * 60_000
    root = data / "historical"
    output = root / "processed"
    output.mkdir(parents=True, exist_ok=True)
    if not symbols or len(set(symbols)) != len(symbols) or not set(symbols) <= set(SYMBOLS):
        raise ValueError("Choose distinct pilot symbols")
    rows = []
    previous = {}
    month = None
    counts = Counter()
    download = processing = 0.
    for row, first, stop in entries(symbols, start, end, interval):
        if row["month"] != month:
            month = row["month"]
            reference = None
        symbol = row["symbol"]
        last = previous.pop(symbol, None)
        row.update(expected=(stop-first)//step, status="failed")
        rows.append(row)
        begin = perf_counter()
        try:
            path, status = obtain(data, row, refresh)
            counts[status] += 1
        except (OSError, ValueError, IncompleteRead) as exc:
            row["error"] = str(exc)
            print(row["url"], exc, flush=True)
            continue
        finally:
            download += perf_counter() - begin
        begin = perf_counter()
        try:
            frame = read_archive(path, symbol, historical=True)
            times = inspect(frame, row, first, stop, step)
            check_grid(times, reference, last, step)
            if month == "2025-06" and interval == "5m":
                row["pilot"] = compare_pilot(data, frame, row)
            row["processed_sha256"] = write_partition(frame, output / (path.stem + ".parquet"))
            previous[symbol] = times[-1]
            reference = times
            row["status"] = "verified"
        except (OSError, ValueError, BadZipFile, zlib.error, pl.exceptions.PolarsError) as exc:
            row["error"] = str(exc)
            print(path.name, exc, flush=True)
        finally:
            processing += perf_counter() - begin
    report = dict(complete=all(r["status"] == "verified" for r in rows), archives=rows)
    save(root / "manifest.json", json.dumps(report, indent=2).encode())
    print(dict(counts), f"acquisition={download:.3f}s processing={processing:.3f}s",
          "peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print("Verified candles", sum(r["actual"] for r in rows if r["status"] == "verified"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=SYMBOLS)
    parser.add_argument("--start", default="2022-07", help="inclusive UTC month")
    parser.add_argument("--end", default="2025-07", help="exclusive UTC month")
    parser.add_argument("--interval", choices=MINUTES, default="5m")
    parser.add_argument("--refresh", action="store_true", help="recheck upstream checksums")
    args = parser.parse_args()
    try:
        report = collect(DATA, **vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    if not report["complete"]:
        raise SystemExit("Incomplete collection. See data/historical/manifest.json")


if __name__ == "__main__":
    main()
