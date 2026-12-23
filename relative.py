"""HH-10 shared pairwise return ranking, offline."""
from itertools import combinations
import json
from pathlib import Path
import platform
import resource
from subprocess import check_output
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch import nn

from archives import digest
import experiment as e
from forward import bootstrap
import history_experiment as h
import pilot
import probabilities as p
import ranking as r

ROOT = h.DATA / "hh10"
PAIRS = list(combinations(range(4), 2))
LEFT, RIGHT = zip(*PAIRS)
MODELS = ("linear", "network")
REFS = ("equal", "majority", "hour", "reverse")


def market():
    names = {"count": "trades", "taker_buy_volume": "taker_buy_base_volume"}
    schema = {"symbol": pl.String, **{names.get(k, k): v for k, v in pilot.SCHEMA.items()}}
    frames = [r.market(symbol) for symbol in r.COINS]
    for frame in frames:
        if list(frame.schema.items()) != list(schema.items()):
            raise ValueError("Unexpected HH-04 schema")
    return frames


def partition(frames, start, stop, count, stats=None):
    parts = [p.partition(frame, start, stop) for frame in frames]
    raw = np.stack([a[1] for a in parts], axis=1)
    prices = np.stack([a[2] for a in parts], axis=1)
    if stats is None:
        stats = dict(mean=raw.mean(0), std=np.where(np.ptp(raw, 0) == 0, 1., raw.std(0)))
    x, actual, times = h.checked((parts[0][0], raw, prices), stats, 6, count)
    x = x.transpose(1, 2).flatten(2)
    if x.shape != (count, 4, 48) or actual.shape != (count, 4) or actual.dtype != np.float64:
        raise ValueError("Unexpected sample dimensions or returns")
    np.testing.assert_array_equal(times, np.arange(start+12*h.STEP-1, stop-6*h.STEP, 6*h.STEP))
    within = pl.col("open_time").is_between(start, stop, closed="left")
    opens = np.stack([f.filter(within)["open"].to_numpy()[:-17:6] for f in frames], 1)
    hour = 100*(prices[11:-6:6]/opens-1)
    return x, stats, dict(close_ms=times, target_ms=times+6*h.STEP, actual=actual, hour=hour)


def differences(values):
    return values[..., LEFT] - values[..., RIGHT]


def model(name):
    if name == "linear":
        return nn.Linear(48, 1, bias=False)
    if name == "network":
        return nn.Sequential(nn.Linear(48, 16), nn.ReLU(), nn.Linear(16, 1, bias=False))
    raise ValueError(name)


def preferences(returns):
    signs = np.sign(differences(returns))
    return torch.tensor((1+signs)/2, dtype=torch.float32), np.sign(signs.sum(0))


def fit(name, seed, x, labels):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    net = model(name)
    opt = torch.optim.Adam(net.parameters(), lr=e.LR)
    losses = []
    for _ in range(e.EPOCHS):
        total = 0.
        for idx in torch.randperm(len(x), generator=order).split(e.BATCH):
            logits = differences(net(x[idx]).squeeze(-1))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        losses.append(total/len(x))
    return net, losses


@torch.inference_mode()
def reload_scores(net, name, path, x):
    torch.save(net.state_dict(), path)
    restored = model(name)
    restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    scores = restored.eval()(x)
    if not torch.isfinite(scores).all() or not torch.equal(scores, net.eval()(x)):
        raise ValueError("Checkpoint mismatch or invalid scores")
    return scores.squeeze(-1).numpy()


def period(frames, date, folder):
    folder.mkdir()
    start, split, stop = r.BOUNDS[date]
    x, stats, train = partition(frames, start, split, 35038)
    v, _, table = partition(frames, split, stop, 1438, stats)
    labels, majority = preferences(train["actual"])
    table["majority"] = np.broadcast_to(majority, (len(v), 6))
    np.savez(folder / "training.npz", **stats, **train)
    for name in MODELS:
        scores = []
        for seed in e.SEEDS:
            key = f"{name}-{seed}"
            net, losses = fit(name, seed, x, labels)
            p.write(folder / f"{key}.json", losses)
            scores.append(reload_scores(net, name, folder / f"{key}.pt", v))
            print(date, key, "verified", flush=True)
        table[name] = np.stack(scores, 1)
    path = folder / "evaluation.npz"
    np.savez(path, **table)
    with np.load(path) as saved:
        for key in table:
            np.testing.assert_array_equal(table[key], saved[key])
        return dict(saved)


def credit(delta, actual):
    return ((1+np.sign(delta)*np.sign(differences(actual)))/2).mean(-1)


def spread(scores, actual):
    return ((r.choose(scores)-r.choose(-scores))*actual).sum(-1)


def metrics(table):
    y = table["actual"]
    hour = table["hour"]
    acc = dict(equal=np.full(len(y), .5), majority=credit(table["majority"], y))
    gaps = {}
    for key, scores in (("hour", hour), ("reverse", -hour)):
        acc[key] = credit(differences(scores), y)
        gaps[key] = spread(scores, y)
    for key in MODELS:
        scores = table[key]
        acc[key] = credit(differences(scores), y[:, None])
        gaps[key] = spread(scores, y[:, None])
    return acc, gaps


def summarize(acc, gaps, seed=None):
    def select(key, a):
        if key in MODELS:
            return a.mean(1) if seed is None else a[:, seed]
        return a

    rows = {k: select(k, a) for k, a in acc.items()}
    gains = {m: {ref: 100*(rows[m]-rows[ref]).mean() for ref in REFS} for m in MODELS}
    gains["network"]["linear"] = 100*(rows["network"]-rows["linear"]).mean()
    return dict(accuracy={k: a.mean() for k, a in rows.items()}, gain_pp=gains,
                spread_pp={k: select(k, a).mean() for k, a in gaps.items()})


def check_primary(table, expected):
    total = 0.
    for t, returns in enumerate(table["actual"].tolist()):
        for seed in range(3):
            for key, weight in (("network", 1), ("linear", -1)):
                scores = table[key][t, seed].tolist()
                for i, j in combinations(range(4), 2):
                    tied = returns[i] == returns[j] or scores[i] == scores[j]
                    correct = (returns[i] > returns[j]) == (scores[i] > scores[j])
                    total += weight*(.5 if tied else correct)
    np.testing.assert_allclose(100*total/(34512*3), expected, atol=1e-12, rtol=0)


def report(tables):
    blocks, groups = [], {}
    pooled = {k: np.concatenate([tables[d][k] for d in h.DATES]) for k in tables[h.DATES[0]]}
    if len(np.unique(pooled["close_ms"])) != 5752 or pooled["actual"].shape != (5752, 4):
        raise ValueError("Unexpected pooled rows")
    for d in (*h.DATES, "pooled"):
        table = pooled if d == "pooled" else tables[d]
        acc, gaps = metrics(table)
        groups[d] = dict(mean=summarize(acc, gaps),
                         seeds={str(s): summarize(acc, gaps, i) for i, s in enumerate(e.SEEDS)})
        if d != "pooled":
            net = acc["network"].mean(1)
            a = r.days(d, table["close_ms"], net-acc["linear"].mean(1))
            b = r.days(d, table["close_ms"], net-.5)
            blocks.append(np.column_stack((a[:, 0], b)))
    gains = groups["pooled"]["mean"]["gain_pp"]["network"]
    check_primary(pooled, gains["linear"])
    ci = dict(zip(("linear", "equal"), (np.array(bootstrap(blocks))*100).tolist()))
    wins = sum(bool(groups[d]["mean"]["gain_pp"]["network"]["linear"] > 0) for d in h.DATES)
    passed = wins >= 3 and min(v[0] for v in ci.values()) > 0 and all(gains[k] > 0 for k in REFS)
    return dict(groups=groups, interval_pp=ci, wins=wins, promising=bool(passed))


def identity():
    names = check_output(["git", "ls-files", "*.py", "HH10.md"], text=True).splitlines()
    files = list(map(Path, names))
    commit = check_output(["git", "log", "-1", "--format=%H", "--", *files], text=True).strip()
    check_output(["git", "diff", "--exit-code", commit, "--", *files])
    if not {"relative.py", "test_relative.py", "HH10.md"}.issubset(names):
        raise ValueError("Missing HH-10 source")
    root = h.DATA / "historical"
    manifest = root / "manifest.json"
    inputs = {manifest.name: digest(manifest)}
    for name, (row, _, _) in h.manifest(manifest.read_bytes()).items():
        if row["symbol"] in r.COINS and row["month"] <= "2025-04":
            inputs[name] = digest(root / "processed" / name)
            if inputs[name] != row["processed_sha256"]:
                raise ValueError(name)
    return dict(commit=commit, source={f.name: digest(f) for f in files}, inputs=inputs,
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              polars=pl.__version__, torch=torch.__version__),
                protocol=Path("HH10.md").read_text(), coins=r.COINS, dates=r.BOUNDS,
                pairs=PAIRS, models=MODELS, seeds=e.SEEDS, epochs=e.EPOCHS, batch=e.BATCH,
                lr=e.LR, stride=6, samples=[35038, 1438], threads=1, device="cpu")


def previous():
    return {str(f.relative_to(h.DATA)): digest(f) for f in sorted(h.DATA.rglob("*"))
            if ROOT not in f.parents and f.is_file()}


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True)
    out = Path(mkdtemp(dir=ROOT, prefix="run-"))
    print(out.name, flush=True)
    p.write(out / "config.json", identity())
    p.write(out / "before.json", previous())
    frames = market()
    tables = {d: period(frames, d, out / d) for d in h.DATES}
    p.write(out / "results.json", report(tables))
    for name, fn in (("config", identity), ("before", previous)):
        if json.loads((out / f"{name}.json").read_text()) != json.loads(json.dumps(fn())):
            raise ValueError(f"{name} changed")
    runtime = dict(seconds=perf_counter()-start,
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    p.write(out / "runtime.json", runtime)
    print(runtime, flush=True)


if __name__ == "__main__":
    main()
