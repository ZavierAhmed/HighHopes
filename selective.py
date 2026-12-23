"""HH-06 offline diagnostic on the successful HH-05 predictions."""
from hashlib import sha256
import json
from tempfile import mkdtemp
from pathlib import Path

import numpy as np
import polars as pl

import history_experiment as h

CONFIG = "da520eee829f8da4e48b2501c6f6b79a9ff7f144835e7560e34e2ab8b80a5c0f"
SEEDS = (42, 123, 456)
LOOKBACK = 336
MODELS = ("A-Long", "B-Long")
RULE = dict(primary=MODELS[0], reason="lowest HH-05 network MAE", secondary=MODELS[1],
            seeds=SEEDS, dates=h.DATES, warmup=LOOKBACK,
            select="abs(p[t]) > linear q90(abs(p[t-336:t])) per date/model/seed",
            score="mean sign(p)*actual pp selected minus eligible, pool dates then average seeds",
            groups=["selected", "skipped", "eligible"], zeros="exclude only for accuracy",
            controls="same-time up/down and zero MAE", numpy=np.__version__)


def checked(table, date, prices):
    columns = ["close_ms", "target_ms", "actual", "zero"]
    for history in h.DAYS:
        columns.extend([f"mean-{history}", f"median-{history}"])
        columns.extend(f"{m}-{history}-{s}" for m in "AB" for s in SEEDS)
    if (table.columns != columns or table.dtypes != [pl.Int64]*2 + [pl.Float64]*18
            or len(table) != 1438 or not np.isfinite(table.to_numpy()).all()):
        raise ValueError(f"{date} invalid predictions")
    table = table.sort("close_ms")
    _, start, stop = h.bounds(date, "Long")
    times = np.arange(start+3600000-1, stop-1800000, 1800000)
    np.testing.assert_array_equal(table["close_ms"].to_numpy(), times)
    np.testing.assert_array_equal(table["target_ms"].to_numpy(), times+1800000)
    closes = prices[:8640][11::6]
    np.testing.assert_array_equal(table["actual"].to_numpy(), 100*(closes[1:]/closes[:-1]-1))
    return table


def verify():
    hashes = {}

    def read(path, expected=None):
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"SHA256 mismatch {path}")
        hashes[str(path.relative_to(h.DATA))] = digest
        return data

    root = h.DATA / "historical"
    parts = h.manifest(read(root / "manifest.json"))
    # Pin the entire reviewed config, including windows, seeds and architecture.
    read(h.OUT / "config.json", CONFIG)
    saved = json.loads(read(h.OUT / "results.json"))
    tables = {}
    for date in h.DATES:
        name = f"ETHUSDT-5m-{date[:7]}.parquet"
        row, start, stop = parts[name]
        eth = pl.read_parquet(read(root / "processed" / name, row["processed_sha256"]))
        h.validate(eth, "ETHUSDT", start, stop)
        table = pl.read_parquet(read(h.OUT / date / "predictions.parquet"))
        tables[date] = checked(table, date, eth["close"].to_numpy())
    for key, value in h.summary(tables).items():
        if saved[key] != value:
            raise ValueError(f"HH-05 mismatch in {key}")
    return tables, hashes


def period(p, y):
    mag = np.abs(p)
    windows = np.lib.stride_tricks.sliding_window_view(mag[:-1], LOOKBACK)
    threshold = np.quantile(windows, .9, axis=1, method="linear")
    return p[LOOKBACK:], y[LOOKBACK:], mag[LOOKBACK:] > threshold


def metrics(p, y, total):
    n = len(p)
    signed = np.sign(p)*y
    right, wrong = int(sum(signed > 0)), int(sum(signed < 0))
    valid = right + wrong
    return dict(count=n, share=n/total, up=int(sum(p > 0)), down=int(sum(p < 0)),
                zero=int(sum(p == 0)), correct=right, incorrect=wrong, excluded=n-valid,
                accuracy=right/valid if valid else None, signed=signed.mean() if n else None,
                always_up=y.mean() if n else None, always_down=-y.mean() if n else None,
                mae=np.abs(p-y).mean() if n else None, zero_mae=np.abs(y).mean() if n else None)


def score(parts):
    p, y, mask = [np.concatenate(v) for v in zip(*parts, strict=True)]
    rows = dict(selected=metrics(p[mask], y[mask], len(p)),
                skipped=metrics(p[~mask], y[~mask], len(p)), eligible=metrics(p, y, len(p)))
    selected = rows["selected"]["signed"]
    rows["difference"] = None if selected is None else selected-rows["eligible"]["signed"]
    return rows


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return None if None in rows else np.mean(rows)


def analyze(tables):
    results, decisions = {}, {}
    for model in MODELS:
        groups = {d: {} for d in (*tables, "pooled")}
        for seed in SEEDS:
            key = f"{model}-{seed}"
            parts = []
            for date, t in tables.items():
                part = period(t[key].to_numpy(), t["actual"].to_numpy())
                parts.append(part)
                decisions[f"{date}/{key}"] = t["close_ms"][LOOKBACK:].to_numpy()[part[2]].tolist()
                groups[date][seed] = score([part])
            groups["pooled"][seed] = score(parts)
        for runs in groups.values():
            runs["mean"] = average(list(runs.values()))
        results[model] = groups
    return results, decisions


def main():
    tables, hashes = verify()
    root = h.DATA / "hh06"
    root.mkdir(exist_ok=True)
    out = Path(mkdtemp(dir=root, prefix="run-"))

    def write(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False))

    write("config.json", dict(**RULE, sha256=hashes))
    results, decisions = analyze(tables)
    for name, digest in hashes.items():
        if sha256((h.DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed {name}")
    write("selected.json", decisions)
    write("results.json", results)
    print(out)


if __name__ == "__main__":
    main()
