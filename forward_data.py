"""HH-08 fixed monthly acquisition. Only main enables downloads."""
from calendar import monthrange
import json
from time import perf_counter

import polars as pl

import archives
import historical
import history_experiment as h
import pilot

ROOT = h.DATA / "hh08"
DATES = tuple(f"2025-{m:02}-01" for m in range(7, 13))
SYMBOL = "ETHUSDT"


def month(date, download=False):
    if date not in DATES:
        raise ValueError("Outside HH-08")
    _, first, _ = h.bounds(date, "Long")
    end = first + monthrange(2025, int(date[5:7]))[1]*h.e.DAY
    name = f"{SYMBOL}-5m-{date[:7]}.zip"
    url = f"{pilot.BASE}/{SYMBOL}/5m/{name}"
    path = ROOT / name
    check = ROOT / (name + ".CHECKSUM")
    if download:
        with (ROOT / "access.log").open("a") as log:
            print(date, url, file=log)
        if not check.exists():
            pilot.save(check, archives.request(url + ".CHECKSUM"))
    expected = archives.checksum(check.read_bytes(), name)
    if download and not path.exists():
        pilot.save(path, archives.request(url))
    if archives.digest(path) != expected:
        raise ValueError(name)
    frame = pilot.read_archive(path, SYMBOL, historical=True)
    row = dict(symbol=SYMBOL, url=url, archive_sha256=expected,
               checksum_sha256=archives.digest(check), stop_exclusive=end)
    historical.inspect(frame, row, first, end, h.STEP)
    return frame, row


def history():
    root = h.DATA / "historical"
    parts = h.manifest((root / "manifest.json").read_bytes())
    frames = []
    for name, (row, start, stop) in parts.items():
        if row["symbol"] != SYMBOL or row["month"] < "2023-07":
            continue
        path = root / "processed" / name
        if archives.digest(path) != row["processed_sha256"]:
            raise ValueError(name)
        frame = pl.read_parquet(path)
        h.validate(frame, SYMBOL, start, stop)
        frames.append(frame)
    return pl.concat(frames)


def main():
    start = perf_counter()
    ROOT.mkdir(exist_ok=True)
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    previous = history()["open_time"][-1]
    rows = {}
    for date in DATES:
        frame, row = month(date, True)
        historical.check_grid(frame["open_time"], None, previous, h.STEP)
        previous = frame["open_time"][-1]
        rows[date] = row
    if sum(r["actual"] for r in rows.values()) != 52992:
        raise ValueError("Incomplete collection")
    pilot.save(manifest, json.dumps(rows, indent=2).encode())
    print("Verified 52992 candles in seconds", perf_counter()-start)


if __name__ == "__main__":
    main()
