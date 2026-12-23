"""HH-05 fixed walk-forward development evaluation, offline only."""
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
import json
import multiprocessing
import platform
import resource
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import archives
import evaluate
import experiment as e
from pilot import DATA, STEP, SYMBOLS, validate

OUT = DATA / "hh05"
SHA = "a9fa325ad569185c701c05e0efa7e4399d9a7805088dbdc02e014300afba8b2d"
DATES = ("2024-07-01", "2024-10-01", "2025-01-01", "2025-04-01")
DAYS = {"Short": 20, "Long": 730}
MODELS = [f"{m}-{h}" for m in "AB" for h in DAYS]


def manifest(content):
    report = json.loads(content)
    rows = report["archives"]
    if report["complete"] is not True or len(rows) != 180:
        raise ValueError("Incomplete HH-04")
    expected = archives.entries(SYMBOLS, "2022-07", "2025-07", "5m")
    parts = {}
    for row, (key, start, stop) in zip(rows, expected, strict=True):
        n = (stop - start) // STEP
        key.update(status="verified", expected=n, actual=n, first_ms=start,
                   last_ms=stop-STEP, duplicates=0, missing_ms=[])
        if any(row[k] != v for k, v in key.items()):
            raise ValueError("Unexpected HH-04 entry")
        name = f"{row['symbol']}-5m-{row['month']}.parquet"
        parts[name] = row, start, stop
    if sha256(content).hexdigest() != SHA:
        raise ValueError("Manifest SHA256 mismatch")
    return parts


def load(root=DATA / "historical"):
    parts = manifest((root / "manifest.json").read_bytes())
    folder = root / "processed"
    if set(folder.iterdir()) != {folder / name for name in parts}:
        raise ValueError("Unexpected or missing partition")
    frames = []
    for name, (row, start, stop) in parts.items():
        content = (folder / name).read_bytes()
        if sha256(content).hexdigest() != row["processed_sha256"]:
            raise ValueError(f"Partition SHA256 mismatch {name}")
        frame = pl.read_parquet(content)
        validate(frame, row["symbol"], start, stop)
        frames.append(frame)
    market = pl.concat(frames)
    if len(market) != 1_578_240:
        raise ValueError("Unexpected candle total")
    return market


def bounds(date, history):
    split = int(datetime.fromisoformat(date).replace(tzinfo=UTC).timestamp()) * 1000
    return split - DAYS[history]*e.DAY, split, split + 30*e.DAY


def checked(part, stats, stride, count):
    times, _, prices = part
    x, y, stamps = e.samples(part, **stats, stride=stride)
    np.testing.assert_array_equal(stamps, times[11:-6:stride] + STEP - 1)
    np.testing.assert_array_equal(y, 100*(prices[17::stride]/prices[11:-6:stride]-1))
    if len(y) != count or stamps[-1] + 6*STEP != times[-1] + STEP - 1:
        raise ValueError("Unexpected sample grid")
    return x, y, stamps


def prepare(frame, date, history):
    start, split, stop = bounds(date, history)
    train = e.aligned_features(frame, start, split)
    raw = train[1]
    std = raw.std(axis=0)
    stats = dict(mean=raw.mean(axis=0), std=np.where(std == 0, 1., std))
    a = checked(train, stats, 1, 5743 if history == "Short" else 210223)
    b = checked(e.aligned_features(frame, split, stop), stats, 6, 1438)
    return stats, a, b


def constants(y, history, n):
    return {f"{name}-{history}": np.full(n, fn(y))
            for name, fn in [("mean", np.mean), ("median", np.median)]}


def fit(x, target, seed):
    updates = 0

    def count(*args):
        nonlocal updates
        updates += 1

    start = perf_counter()
    with register_optimizer_step_post_hook(count):
        net, losses = e.train(x, target, seed)
    if updates != e.EPOCHS * ((len(x)+e.BATCH-1)//e.BATCH):
        raise ValueError("Unexpected Adam steps")
    return net, dict(seconds=perf_counter()-start, losses=losses, updates=updates)


def period(date):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frame = load()
    folder = OUT / date
    folder.mkdir()
    runs = {}
    pred = {}
    for history in DAYS:
        stats, (x, y, _), (v, actual, times) = prepare(frame, date, history)
        np.savez(folder / f"{history}.npz", **stats)
        if not pred:
            pred.update(close_ms=times, target_ms=times+6*STEP, actual=actual,
                        zero=np.zeros_like(actual))
        np.testing.assert_array_equal(pred["close_ms"], times)
        np.testing.assert_array_equal(pred["actual"], actual)
        pred.update(constants(y, history, len(actual)))
        target = torch.tensor(y, dtype=torch.float32)
        for model in "AB":
            tx, vx = e.inputs(x, model), e.inputs(v, model)
            for seed in e.SEEDS:
                name = f"{model}-{history}-{seed}"
                net, runs[name] = fit(tx, target, seed)
                pred[name] = e.save_verify(net, vx, folder / f"{name}.pt")
                print(date, name, runs[name]["updates"], "reload OK", flush=True)
            del tx
        del x
    (folder / "training.json").write_text(json.dumps(runs, indent=2, allow_nan=False))
    table = pl.DataFrame(pred)
    path = folder / "predictions.parquet"
    table.write_parquet(path)
    if not table.equals(pl.read_parquet(path)):
        raise ValueError("Prediction readback failed")
    return runs, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def scores(table):
    y = table["actual"].to_numpy()
    rows = {k: dict(**evaluate.metrics(y, table[k].to_numpy()), actual_sd=y.std())
            for k in table.columns[3:]}
    for model in MODELS:
        runs = [rows[f"{model}-{s}"] for s in e.SEEDS]
        for label, fn in [("mean", np.mean), ("sd", np.std)]:
            rows[f"{model}-{label}"] = {
                k: fn([r[k] for r in runs]) if all(r[k] is not None for r in runs) else None
                for k in runs[0]}
    changes = {}
    for model in MODELS:
        history = model.split("-")[1]
        for seed in (*e.SEEDS, "mean"):
            key = f"{model}-{seed}"
            refs = ["zero", f"mean-{history}", f"median-{history}"]
            if history == "Long":
                refs.append(f"{model[0]}-Short-{seed}")
            if model.startswith("B"):
                refs.append(f"A-{history}-{seed}")
            changes[key] = {r: 100*(rows[key]["mae"]/rows[r]["mae"]-1) for r in refs}
    return dict(metrics=rows, mae_change_pct=changes)


def summary(tables):
    combined = pl.concat(list(tables.values()))
    if len(combined) != 5752 or combined["close_ms"].n_unique() != 5752:
        raise ValueError("Unexpected combined grid")
    periods = {d: scores(t) for d, t in tables.items()}
    aggregate = scores(combined)
    wins = {k: sum(bool(p["mae_change_pct"][k]["zero"] < 0) for p in periods.values())
            for k in aggregate["mae_change_pct"]}
    return dict(periods=periods, aggregate=aggregate, periods_beating_zero=wins)


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False))


def main():
    start = perf_counter()
    OUT.mkdir()
    config = dict(manifest_sha256=SHA, symbols=SYMBOLS, step_ms=STEP, candles=1578240,
                  windows_utc_ms={d: {h: bounds(d, h) for h in DAYS} for d in DATES},
                  history_days=DAYS, models=MODELS, seeds=e.SEEDS, strides=[1, 6],
                  window=e.WINDOW, horizon=e.HORIZON, target="ETHUSDT return pp",
                  features="experiment.aligned_features", normalization="training population z",
                  mask_A="zero non-ETH after normalization", architecture=str(e.network()),
                  optimizer="Adam", lr=e.LR, epochs=e.EPOCHS, batch=e.BATCH, loss="MSE",
                  baselines=["zero", "training mean and median per history"], primary="MAE",
                  deterministic=True, device="cpu", workers=4, torch_threads_each=1,
                  python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__, polars=pl.__version__)
    write("config.json", config)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        runs, peaks = zip(*pool.map(period, DATES))
    tables = {d: pl.read_parquet(OUT / d / "predictions.parquet") for d in DATES}
    write("results.json", dict(training=dict(zip(DATES, runs)), **summary(tables),
                               worker_peak_kib=peaks, seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
