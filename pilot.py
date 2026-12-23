"""High Hopes HH-01. All archive timestamps are UTC milliseconds."""
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import polars as pl

DATA = Path(__file__).resolve().parent / "data"
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
START, END = (int(datetime(2025, m, 1, tzinfo=UTC).timestamp()) * 1000 for m in (6, 7))
STEP = 300_000
EXPECTED = set(range(START, END, STEP))


def fetch(url):
    with urlopen(url, timeout=45) as response:
        return response.read()


def save(path, content):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(content)
    temp.replace(path)


def archive(symbol, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{symbol}-5m-2025-06.zip"
    check = path.with_suffix(".zip.CHECKSUM")
    url = f"{BASE}/{symbol}/5m/{path.name}"
    manifest = check.read_bytes() if check.exists() else fetch(url + ".CHECKSUM")
    fields = manifest.decode("ascii").split()
    if len(fields) != 2 or fields[1].lstrip("*") != path.name or len(fields[0]) != 64:
        raise ValueError(f"{symbol}: invalid checksum manifest")
    digest = fields[0].lower()
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        status = "cached"
    else:
        if path.exists():
            print(symbol, "cached SHA256 mismatch, downloading again")
        content = fetch(url)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"{symbol}: downloaded SHA256 mismatch")
        save(path, content)
        status = "downloaded"
    if not check.exists():
        save(check, manifest)
    print(symbol, status, "SHA256 OK", digest)
    return path


PRICES = ["open", "high", "low", "close"]
SCHEMA = {
    "open_time": pl.Int64,
    **dict.fromkeys(PRICES, pl.Float64),
    "volume": pl.Float64,
    "close_time": pl.Int64,
    "quote_volume": pl.Float64,
    "count": pl.Int64,
    "taker_buy_volume": pl.Float64,
    "taker_buy_quote_volume": pl.Float64,
    "ignore": pl.String,
}


def read_archive(path, symbol, *, historical=False):
    with ZipFile(path) as zipped:
        if zipped.namelist() != [path.stem + ".csv"]:
            raise ValueError(f"{symbol}: unexpected ZIP contents")
        raw = zipped.read(path.stem + ".csv")
    first = raw.split(b"\n", 1)[0].strip()
    header = first == ",".join(SCHEMA).encode()
    if not header and not (historical and first.split(b",")[0].isdigit()):
        raise ValueError(f"{symbol}: unexpected CSV header {raw[:180]!r}")
    frame = pl.read_csv(raw, schema=SCHEMA, has_header=header)
    if not historical:
        frame = frame.drop("ignore")
    return (frame
            .rename({"count": "trades", "taker_buy_volume": "taker_buy_base_volume"})
            .select(pl.lit(symbol).alias("symbol"), pl.all()))


def validate(frame, symbol, start=START, end=END, step=STEP):
    times = frame["open_time"].to_list()
    unique = set(times)
    missing = len(set(range(start, end, step)) - unique)
    duplicates = len(times) - len(unique)
    summary = f"{symbol} rows={len(times)} missing={missing} duplicates={duplicates}"
    if any(frame.null_count().row(0)):
        raise ValueError(summary + " null value")
    errors = []
    if not times or times[0] != start or times[-1] != end - step:
        errors.append("date boundaries")
    if any(b - a != step for a, b in zip(times, times[1:])):
        errors.append("open interval")
    col = pl.col
    volumes = ["volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]
    checks = {
        "symbol": col("symbol") != symbol,
        "close interval": col("close_time") != col("open_time") + step - 1,
        "non-finite": ~pl.all_horizontal(pl.col(PRICES + volumes).is_finite()),
        "price": pl.any_horizontal(pl.col(PRICES) <= 0),
        "OHLC": (col("high") < pl.max_horizontal("open", "close")) |
                (col("low") > pl.min_horizontal("open", "close")),
        "volume": pl.any_horizontal(pl.col(volumes) < 0),
        "trades": col("trades") < 0,
    }
    flags = frame.select(expr.any().alias(name) for name, expr in checks.items())
    errors.extend(name for name, bad in flags.row(0, named=True).items() if bad)
    if missing or duplicates or errors:
        raise ValueError(summary + " " + ", ".join(errors))
    return summary


def main():
    frames = []
    for symbol in SYMBOLS:
        path = archive(symbol, DATA / "raw")
        frame = read_archive(path, symbol)
        print(validate(frame, symbol))
        frames.append(frame)
    dataset = pl.concat(frames)
    output = DATA / "um-5m-2025-06.parquet"
    temp = output.with_suffix(".parquet.part")
    dataset.write_parquet(temp)
    if not dataset.equals(pl.read_parquet(temp)):
        raise ValueError("Parquet round trip failed")
    temp.replace(output)
    print(f"{dataset.height} candles saved to {output}")


if __name__ == "__main__":
    main()
