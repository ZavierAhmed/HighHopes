"""HH-08 offline expanding calendar with fixed 730-day training windows."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

import probabilities as p
from forward_data import DATES, ROOT, h, history, month
from archives import digest

e = h.e
SEEDS = tuple(map(str, e.SEEDS))
OUT = ROOT / "run"


def train(frame, date):
    start, split, _ = h.bounds(date, "Long")
    part = p.partition(frame, start, split)
    raw = part[1]
    std = raw.std(0)
    stats = dict(mean=raw.mean(0), std=np.where(std == 0, 1., std))
    x, r, _ = h.checked(part, stats, 1, 210223)
    stats.update(p.controls(r, p.activity(raw, 1)))
    return stats, x.flatten(1), torch.from_numpy(p.labels(r, stats["c"]))


def evaluate(frame, date, stats, models, folder):
    _, split, stop = h.bounds(date, "Long")
    part = p.partition(frame, split, stop)
    v, actual, times = h.checked(part, {k: stats[k] for k in ("mean", "std")}, 6, 1438)
    a = p.activity(part[1], 6)
    pred = dict(close_ms=times, target_ms=times+6*h.STEP, actual=actual,
                y=p.labels(actual, stats["c"]), activity=a, selected=p.selection(a),
                frequency=np.tile(stats["frequency"], (len(a), 1)),
                bins=stats["bins"][stats["edges"].searchsorted(a, side="right")])
    with torch.inference_mode():
        for seed, model in models.items():
            restored = p.network()
            restored.load_state_dict(torch.load(folder / f"{seed}.pt", weights_only=True,
                                                map_location="cpu"))
            x = v.flatten(1)
            prob = restored.eval()(x).softmax(1)
            if not torch.equal(prob, model.eval()(x).softmax(1)):
                raise ValueError("Reload mismatch")
            pred[seed] = prob.double().numpy()
    path = folder / "predictions.npz"
    np.savez(path, **pred)
    with np.load(path) as saved:
        for key in pred:
            np.testing.assert_array_equal(saved[key], pred[key])
        return dict(saved)


def differences(pred):
    d = pred["y"]-1

    def loss(key):
        down, _, up = pred[key].T
        return np.column_stack(((up-down-d)**2, (up+down-abs(d))**2))

    return loss("bins") - np.mean([loss(k) for k in SEEDS], axis=0)


def blocks(date, pred):
    _, split, stop = h.bounds(date, "Long")
    times = np.arange(split+12*h.STEP-1, stop-6*h.STEP, 6*h.STEP)
    np.testing.assert_array_equal(pred["close_ms"], times)
    np.testing.assert_array_equal(pred["target_ms"], times+6*h.STEP)
    daily = np.zeros((30, 3))
    np.add.at(daily, (times-split)//e.DAY, np.column_stack((differences(pred), np.ones(len(times)))))
    return daily


def bootstrap(days):
    rng = np.random.default_rng(707)
    totals = np.zeros((10000, 3))
    for daily in days:
        totals += daily[rng.integers(30, size=(10000, 30))].sum(1)
    return np.percentile(totals[:, :2]/totals[:, 2:], [2.5, 97.5],
                         axis=0, method="linear").T.tolist()


def scores(parts, selected=False):
    if selected and not any(t["selected"].any() for t in parts):
        return dict(n=0)
    result = p.score(parts, selected)
    for key, row in result["rows"].items():
        row["large"] = row["UP"] + row["DOWN"]
        row.pop("delta", None)
    result["observed_large"] = 1-result["observed"][1]
    if not selected:
        result["gain"] = np.concatenate([differences(t) for t in parts]).mean(0).tolist()
    return result


def report(tables):
    days = [blocks(date, t) for date, t in tables.items()]
    groups = {date: [t] for date, t in tables.items()}
    groups["pooled"] = list(tables.values())
    full = {k: scores(v) for k, v in groups.items()}
    interval = bootstrap(days)
    pooled = full["pooled"]
    rows = pooled["rows"]
    wins = sum(full[d]["gain"][0] > 0 for d in tables)
    supported = (rows["mean"]["direction"] < min(pooled["zero"], rows["bins"]["direction"],
                                                rows["frequency"]["direction"])
                 and interval[0][0] > 0 and wins >= 4)
    return dict(all=full, interval=interval, wins=wins, supported=bool(supported),
                omit={d: scores([v for k, v in tables.items() if k != d]) for d in tables},
                selected={k: scores(v, True) for k, v in groups.items()})


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = ROOT / "manifest.json"
    rows = json.loads(manifest.read_text())
    prior = history()
    OUT.mkdir()
    p.write(OUT / "config.json", dict(protocol=(ROOT / "freeze").read_text().strip(),
            rules=Path("HH08.md").read_text(), seeds=e.SEEDS, torch=torch.__version__,
            numpy=np.__version__, polars=pl.__version__, manifest=digest(manifest),
            source={f.name: digest(f) for f in Path(".").glob("*.py")},
            bounds={d: h.bounds(d, "Long") for d in DATES}))
    tables = {}
    for date in DATES:
        folder = OUT / date
        folder.mkdir()
        stats, x, y = train(prior, date)
        np.savez(folder / "training.npz", **stats)
        models = {}
        for seed in e.SEEDS:
            tick = perf_counter()
            net, losses = p.fit(x, y, seed)
            torch.save(net.state_dict(), folder / f"{seed}.pt")
            models[str(seed)] = net
            p.write(folder / f"{seed}.json", dict(seconds=perf_counter()-tick, losses=losses))
        frame, row = month(date)
        if row != rows[date]:
            raise ValueError(date)
        with np.load(folder / "training.npz") as saved:
            for k in stats:
                np.testing.assert_array_equal(stats[k], saved[k])
            tables[date] = evaluate(frame, date, dict(saved), models, folder)
        prior = pl.concat([prior, frame])
        print(date, "verified", flush=True)
    p.write(OUT / "scores.json", report(tables))
    p.write(OUT / "runtime.json", dict(seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
