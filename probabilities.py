"""HH-07 offline ETH probability experiment."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import platform
import resource
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch import nn

import experiment as e
import history_experiment as h
import selective as s

ROOT = h.DATA / "hh07"
CLASSES = ("DOWN", "MIDDLE", "UP")


def snapshot():
    return {str(p.relative_to(h.DATA)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(h.DATA.rglob("*")) if ROOT not in p.parents and p.is_file()}


def market():
    root = h.DATA / "historical"
    frames = []
    for name, (row, start, stop) in h.manifest((root / "manifest.json").read_bytes()).items():
        if row["symbol"] != "ETHUSDT" or row["month"] > "2025-04":
            continue
        data = (root / "processed" / name).read_bytes()
        if sha256(data).hexdigest() != row["processed_sha256"]:
            raise ValueError(name)
        frame = pl.read_parquet(data)
        h.validate(frame, "ETHUSDT", start, stop)
        frames.append(frame)
    return pl.concat(frames)


def partition(frame, start, stop):
    rows = frame.filter(pl.col("open_time").is_between(start, stop, closed="left"))
    times = rows["open_time"].to_numpy()
    np.testing.assert_array_equal(times, np.arange(start, stop, h.STEP))
    op, high, low, close, q, buy = rows.select(
        "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"
    ).to_numpy().T
    imbalance = np.divide(2*buy, q, out=np.ones_like(q), where=q != 0) - 1
    raw = np.column_stack((np.log(close/op), np.log(high/low), np.log1p(q), imbalance))
    return times, raw, close


def activity(raw, stride):
    windows = np.lib.stride_tricks.sliding_window_view(abs(raw[:-6, 0]), 12)
    return windows[::stride].mean(axis=1)


def selection(a):
    return np.r_[np.zeros(s.LOOKBACK, bool), s.period(a, a)[2]]


def benchmark(frame):
    tables, hashes = s.verify()
    masks, eligible, selected = {}, [], []
    for date, table in tables.items():
        _, start, stop = h.bounds(date, "Long")
        times, raw, close = partition(frame, start, stop)
        np.testing.assert_array_equal(times[11:-6:6]+h.STEP-1, table["close_ms"].to_numpy())
        y = abs(table["actual"].to_numpy())
        masks[date] = selection(activity(raw, 6))
        eligible.extend(y[s.LOOKBACK:])
        selected.extend(y[masks[date]])
    result = [*[int(m.sum()) for m in masks.values()], len(eligible),
              round(float(np.mean(selected)), 6), round(float(np.mean(eligible)), 6)]
    print("Benchmark", result, flush=True)
    if result != [99, 115, 152, 77, 4408, .534070, .328151]:
        raise ValueError("Investigate activity benchmark before fitting")
    return masks, result, hashes


def labels(r, c):
    return np.where(r > c, 2, np.where(r < -c, 0, 1))


def controls(r, a):
    c = np.quantile(abs(r), .75, method="linear")
    y = labels(r, c)
    edges = np.quantile(a, np.arange(1, 10)/10, method="linear")
    counts = np.zeros((10, 3), int)
    np.add.at(counts, (edges.searchsorted(a, side="right"), y), 1)
    return dict(c=c, edges=edges, bins=(counts+1)/(counts.sum(1, keepdims=True)+3),
                counts=counts, frequency=counts.sum(0)/len(y))


def prepare(frame, date):
    start, split, stop = h.bounds(date, "Long")
    train = partition(frame, start, split)
    valid = partition(frame, split, stop)
    raw = train[1]
    std = raw.std(0)
    stats = dict(mean=raw.mean(0), std=np.where(std == 0, 1., std))
    x, r, _ = h.checked(train, stats, 1, 210223)
    v, actual, times = h.checked(valid, stats, 6, 1438)
    stats.update(controls(r, activity(raw, 1)))
    a = activity(valid[1], 6)
    pred = dict(close_ms=times, target_ms=times+6*h.STEP, actual=actual,
                y=labels(actual, stats["c"]), activity=a,
                frequency=np.tile(stats["frequency"], (len(a), 1)),
                bins=stats["bins"][stats["edges"].searchsorted(a, side="right")])
    return stats, x.flatten(1), torch.from_numpy(labels(r, stats["c"])), v.flatten(1), pred


def network():
    return nn.Sequential(nn.Linear(48, 16), nn.ReLU(), nn.Linear(16, 3))


@torch.inference_mode()
def checkpoint(net, v, path):
    p = net.eval()(v).softmax(1)
    torch.save(net.state_dict(), path)
    restored = network()
    restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if not torch.equal(p, restored.eval()(v).softmax(1)):
        raise ValueError("Reload mismatch")
    return p.double().numpy()


def fit(x, y, seed):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=e.LR)
    losses = []
    for _ in range(e.EPOCHS):
        total = 0.
        for idx in torch.randperm(len(x), generator=order).split(e.BATCH):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        losses.append(total/len(x))
    return net, losses


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def worker(folder, mask):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stats, x, y, v, pred = prepare(market(), folder.name)
    np.savez(folder / "training.npz", **stats)
    pred["selected"] = mask
    for seed in e.SEEDS:
        start = perf_counter()
        net, losses = fit(x, y, seed)
        pred[str(seed)] = checkpoint(net, v, folder / f"{seed}.pt")
        write(folder / f"{seed}.json", dict(losses=losses, seconds=perf_counter()-start))
        print(folder.name, seed, "reload OK", flush=True)
    path = folder / "predictions.npz"
    np.savez(path, **pred)
    with np.load(path) as saved:
        for k, value in pred.items():
            np.testing.assert_array_equal(saved[k], value)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def metrics(y, p):
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-7)
    down, middle, up = p.T
    return dict(direction=np.mean((up-down-(y-1))**2),
                size=np.mean((up+down-abs(y-1))**2),
                brier=np.mean(((p-np.eye(3)[y])**2).sum(1)),
                **dict(zip(CLASSES, p.mean(0))))


def score(parts, selected):
    mask = np.concatenate([p["selected"] for p in parts]) if selected else slice(None)

    def pooled(key):
        return np.concatenate([p[key] for p in parts])[mask]

    y = pooled("y")
    seeds = list(map(str, e.SEEDS))
    rows = {k: metrics(y, pooled(k)) for k in ["frequency", "bins", *seeds]}
    rows["mean"] = s.average([rows[k] for k in seeds])
    zero = np.mean((y-1)**2)
    for k in [*seeds, "mean"]:
        row = rows[k]
        row["delta"] = {metric: {ref: row[metric]-rows[ref][metric]
                                 for ref in ("frequency", "bins")}
                        for metric in ("direction", "size")}
        row["delta"]["direction"]["zero"] = row["direction"]-zero
    return dict(n=len(y), observed=(np.bincount(y, minlength=3)/len(y)).tolist(),
                zero=zero, rows=rows)


def report(out):
    tables = {}
    for date in h.DATES:
        with np.load(out / date / "predictions.npz") as pred:
            tables[date] = dict(pred)
    groups = {d: [p] for d, p in tables.items()}
    groups["pooled"] = list(tables.values())
    return {name: {date: score(parts, selected) for date, parts in groups.items()}
            for name, selected in [("all", False), ("selected", True)]}


def main():
    start = perf_counter()
    before = snapshot()
    masks, result, hashes = benchmark(market())
    ROOT.mkdir(exist_ok=True)
    out = Path(mkdtemp(dir=ROOT, prefix="run-"))
    print(out, flush=True)
    for date in h.DATES:
        (out / date).mkdir()
    write(out / "config.json", dict(
        before_sha256=before, verified_forecasts=hashes, benchmark=result,
        source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in Path(".").glob("*.py")},
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        polars=pl.__version__, platform=platform.platform(), seeds=e.SEEDS,
        utc_ms_start_split_stop_exclusive={d: h.bounds(d, "Long") for d in h.DATES},
        step_ms=h.STEP, strides=[1, 6], samples=[210223, 1438],
        inputs="ETHUSDT t-11:t inclusive oldest first log(C/O), log(H/L), log1p(Q), "
               "2*buyQ/Q-1 (zero if Q=0), unique train candle population z (constant divisor 1)",
        target="100*(C[t+6]/C[t]-1), strict outside +/- linear train abs q75 else MIDDLE",
        classes=CLASSES, model="float32 Linear48-16 ReLU Linear16-3, softmax evaluation",
        loss="unweighted logits cross entropy", optimizer="Adam defaults except lr",
        lr=e.LR, batch=e.BATCH, epochs=e.EPOCHS, workers=4, deterministic=True,
        device="cpu", threads_each=1, shuffle="separate same-seed randperm each epoch, keep tail",
        activity="mean abs raw log(C/O) over input. Per date > linear q90 previous 336 after warmup",
        controls="training frequencies, training activity linear deciles right (n_class+1)/(n_bin+3)",
        primary="all rows mean squared error of UP-DOWN vs class index minus one, include zero",
        secondary="MSE UP+DOWN vs abs(index-1), mean summed three-class Brier, selected diagnostic",
        aggregation="pool rows per seed then average metrics, network minus control"))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        peaks = list(pool.map(worker, [out / d for d in h.DATES], masks.values()))
    write(out / "scores.json", report(out))
    after = snapshot()
    write(out / "after.json", after)
    if before != after:
        raise ValueError("Previous files changed")
    write(out / "runtime.json", dict(seconds=perf_counter()-start, workers_peak_kib=peaks,
                                     parent_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main()
