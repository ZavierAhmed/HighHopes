"""HH-03 frozen CPU evaluation."""
import hashlib
import json
import resource
from time import perf_counter

import numpy as np
import polars as pl
import torch

import experiment as e
from pilot import DATA, END, STEP, SYMBOLS

OUT = DATA / "hh03"
RUNS = [f"{m}{s}" for m in "AB" for s in e.SEEDS]


def hashes():
    paths = [e.SOURCE, *sorted(e.OUT.iterdir())]
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(DATA.parent)}\n"
                   for p in paths)


def check_inputs():
    path = OUT / "inputs.sha256"
    current = hashes()
    if not path.exists():
        path.write_text(current)
    if path.read_text() != current:
        raise ValueError("Input hash mismatch")


def batch(frame, start, stop, stats):
    times, raw, prices = e.aligned_features(frame, start, stop)
    with np.load(stats) as params:
        x, y, stamps = e.samples((times, raw, prices), **params, stride=6)
    expected = np.arange(start + 12 * STEP - 1, stop - 6 * STEP, 6 * STEP)
    if len(times) != 1440 or len(y) != 238 or not np.array_equal(stamps, expected):
        raise ValueError("Unexpected grid")
    np.testing.assert_array_equal(y, 100 * (prices[17::6] / prices[11:-6:6] - 1))
    return x, y, stamps


def restore(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = e.network()
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False), state


@torch.inference_mode()
def predict(models, sample, train_mean):
    x, y, stamps = sample
    pred = dict(zero=np.zeros(len(y)), mean=np.full(len(y), train_mean))
    for name, (net, state) in models.items():
        pred[name] = net(e.inputs(x, name[0])).flatten().double().numpy()
        if any(not torch.equal(v, state[k]) for k, v in net.state_dict().items()):
            raise ValueError(f"Changed weights in {name}")
    return pl.DataFrame(dict(close_time_ms=stamps, actual=y, **pred))


def metrics(y, p):
    row = e.metrics(y, p)
    correct = int(((np.sign(y) == np.sign(p)) & (y != 0)).sum())
    return dict(**row, correct=correct, incorrect=len(y)-row["excluded"]-correct)


def scores(table):
    y = table["actual"].to_numpy()
    rows = {k: metrics(y, table[k].to_numpy()) for k in table.columns[2:]}
    for model in "AB":
        runs = [rows[model + str(seed)] for seed in e.SEEDS]
        for label, fn in [("mean", np.mean), ("std", np.std)]:
            rows[model + label] = {k: fn([r[k] for r in runs]) for k in runs[0]}
    return rows


def verify(frame, models):
    config = json.loads((e.OUT / "config.json").read_text())
    expected = dict(sha256=e.SHA, symbols=list(SYMBOLS), seeds=list(e.SEEDS),
                    window=12, horizon=6, strides=[1, 6], utc_ms=[e.START, e.VAL, e.RESERVED],
                    architecture=str(e.network()), mask_A="zero non-ETH after standardization")
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError("Incompatible HH-02 configuration")
    saved = pl.read_parquet(e.OUT / "validation.parquet")
    mean = saved["mean"][0]
    sample = batch(frame, e.VAL, e.RESERVED, e.OUT / "normalization.npz")
    reproduced = predict(models, sample, mean)
    if not reproduced.equals(saved):
        raise ValueError("Validation reproduction failed")
    rows = scores(reproduced)
    original = json.loads((e.OUT / "results.json").read_text())["scores"]
    for name, row in rows.items():
        for key in row.keys() - {"correct", "incorrect"}:
            if original[name][key] != row[key]:
                raise ValueError(f"Validation mismatch {name} {key}")
    return mean, rows


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    check_inputs()
    frame = e.load_market()
    models = {k: restore(e.OUT / f"{k}.pt") for k in RUNS}
    mean, validation = verify(frame, models)
    print("Validation reproduced exactly")
    reserved = frame.filter(pl.col("open_time").is_between(e.RESERVED, END, closed="left"))
    counts = dict(reserved.group_by("symbol").len().rows())
    if counts != dict.fromkeys(SYMBOLS, 1440):
        raise ValueError(counts)
    sample = batch(reserved, e.RESERVED, END, e.OUT / "normalization.npz")
    table = predict(models, sample, mean)
    testing = scores(table)
    changes = {}
    for k, row in testing.items():
        if k.endswith("std"):
            continue
        refs = {r: testing[r]["mae"] for r in ("zero", "mean", "Amean")}
        refs["validation"] = validation[k]["mae"]
        changes[k] = {r: 100 * (row["mae"] / v - 1) for r, v in refs.items()}
    table.write_parquet(OUT / "testing.parquet")
    if not table.equals(pl.read_parquet(OUT / "testing.parquet")):
        raise ValueError("Parquet readback failed")
    check_inputs()
    config = dict(utc_ms_half_open=[e.RESERVED, END], candles=counts, samples=len(table),
                  symbols=SYMBOLS, window=12, horizon=6, stride=6, seeds=e.SEEDS,
                  device="cpu", threads=1, train_mean=mean, source="../hh02/config.json",
                  normalization="../hh02/normalization.npz", inference_only=True)
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    result = dict(validation=validation, testing=testing, mae_change_pct_vs=changes,
                  seconds=perf_counter()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(counts, len(table), result["seconds"], result["peak_kib"])


if __name__ == "__main__":
    main()
