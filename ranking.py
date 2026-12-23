"""HH-09 offline ranking with the original HH-07 checkpoints."""
from hashlib import sha256
import json
from pathlib import Path
import resource
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import polars as pl
import torch

from archives import digest
import historical
import history_experiment as h
import probabilities as p

ROOT = h.DATA / "hh09"
# Digest of sorted relative file names and hashes in the original HH-07 run.
ORIGINAL = "a26107f471c1183a7e3f660d378e9d4e259454b8b9161c016b533c119cd6ac23"
# Published HH-07 source differs from the pre-commit hash in its saved config.
PUBLISHED = "4768d4997efc1a683423cb2f49d39d1efd565369ffe23fecdda25b388e0c793e"
COINS = ("BTCUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
SEEDS = ("42", "123", "456")
METHODS = (*SEEDS, "percentile", "probability")
BOUNDS = {d: h.bounds(d, "Long") for d in h.DATES}


def hashes(root):
    return {str(f.relative_to(root)): digest(f) for f in sorted(root.rglob("*"))
            if ROOT not in f.parents and f.is_file()}


def run_digest(root):
    return sha256(json.dumps(hashes(root), sort_keys=True).encode()).hexdigest()


def source():
    runs = sorted(path.parent for path in p.ROOT.glob("run-*/scores.json"))
    original = [r for r in runs if run_digest(r) == ORIGINAL]
    if not original:
        raise ValueError("Original HH-07 files missing or changed")
    root = original[0]
    config = json.loads((root / "config.json").read_text())
    expected = dict(seeds=list(map(int, SEEDS)), classes=list(p.CLASSES),
                    utc_ms_start_split_stop_exclusive={d: list(b) for d, b in BOUNDS.items()},
                    model="float32 Linear48-16 ReLU Linear16-3, softmax evaluation",
                    device="cpu", threads_each=1, step_ms=h.STEP, samples=[210223, 1438],
                    strides=[1, 6])
    for run in runs:
        other = json.loads((run / "config.json").read_text())
        if any(other[k] != v for k, v in expected.items()):
            raise ValueError("HH-07 configuration mismatch")
        if run != root:
            for date in h.DATES:
                name = Path(date) / "predictions.npz"
                with np.load(root / name) as ref, np.load(run / name) as alt:
                    for k in ref:
                        np.testing.assert_array_equal(ref[k], alt[k])
    if digest(Path("probabilities.py")) != PUBLISHED:
        raise ValueError("Expected published HH-07 implementation")
    for name in ("history_experiment.py", "experiment.py"):
        if config["source_sha256"][name] != digest(Path(name)):
            raise ValueError(name)
    return root


def market(symbol):
    root = h.DATA / "historical"
    frames = []
    for name, (row, start, stop) in h.manifest((root / "manifest.json").read_bytes()).items():
        if row["symbol"] != symbol or row["month"] > "2025-04":
            continue
        data = (root / "processed" / name).read_bytes()
        if sha256(data).hexdigest() != row["processed_sha256"]:
            raise ValueError(name)
        frame = pl.read_parquet(data)
        historical.inspect(frame, row.copy(), start, stop, h.STEP)
        frames.append(frame)
    return pl.concat(frames)


def grid(date):
    _, split, stop = BOUNDS[date]
    return np.arange(split+12*h.STEP-1, stop-6*h.STEP, 6*h.STEP)


@torch.inference_mode()
def predict(date, checkpoint, x):
    trained_for, models = checkpoint
    if date != trained_for or tuple(models) != SEEDS:
        raise ValueError("Wrong date or seeds")
    return {s: net(x).softmax(1).double().numpy() for s, net in models.items()}


def replay(root):
    eth = market("ETHUSDT")
    checkpoints, parts = {}, []
    for date in h.DATES:
        folder = root / date
        stats, _, _, x, pred = p.prepare(eth, date)
        with np.load(folder / "training.npz") as saved:
            for k in stats:
                np.testing.assert_array_equal(stats[k], saved[k])
        models = {}
        for s in SEEDS:
            net = p.network()
            state = torch.load(folder / f"{s}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(state, strict=True)
            models[s] = net.eval().requires_grad_(False)
        checkpoints[date] = date, models
        pred["selected"] = p.selection(pred["activity"])
        pred.update(predict(date, checkpoints[date], x))
        np.testing.assert_array_equal(pred["close_ms"], grid(date))
        with np.load(folder / "predictions.npz") as saved:
            for k in pred:
                np.testing.assert_array_equal(pred[k], saved[k])
        parts.append(pred)
    saved = json.loads((root / "scores.json").read_text())
    for group, selected in (("all", False), ("selected", True)):
        if p.score(parts, selected) != saved[group]["pooled"]:
            raise ValueError("HH-07 pooled scores differ")
    size = saved["all"]["pooled"]["rows"]["mean"]["size"]
    if round(size, 6) != .197408:
        raise ValueError("ETH size Brier mismatch")
    print("ETH replay verified", size, flush=True)
    return checkpoints, size


def ranges(raw, stride):
    return np.lib.stride_tricks.sliding_window_view(raw[:-6, 1], 12)[::stride].mean(1)


def controls(returns, history, current):
    rank = np.sort(history).searchsorted(current, side="right") / len(history)
    stats = p.controls(returns, history)
    counts = stats["counts"][stats["edges"].searchsorted(current, side="right")]
    prob = (counts[:, 0]+counts[:, 2]+2)/(counts.sum(1)+3)
    return rank, prob, stats["c"]


def events(actual, c):
    return abs(actual) > c


def forecast(frame, date, checkpoint):
    start, split, stop = BOUNDS[date]
    train = p.partition(frame, start, split)
    valid = p.partition(frame, split, stop)
    raw = train[1]
    sd = raw.std(0)
    stats = dict(mean=raw.mean(0), std=np.where(np.ptp(raw, axis=0) == 0, 1., sd))
    returns = h.checked(train, stats, 1, 210223)[1]
    x, actual, times = h.checked(valid, stats, 6, 1438)
    np.testing.assert_array_equal(times, grid(date))
    rank, prob, c = controls(returns, ranges(raw, 1), ranges(valid[1], 6))
    predictions = np.stack(list(predict(date, checkpoint, x.flatten(1)).values()), 1)
    scores = np.column_stack((predictions[:, :, 0]+predictions[:, :, 2], rank, prob))
    return dict(**stats, close_ms=times, target_ms=times+6*h.STEP, actual=actual,
                c=c, predictions=predictions, scores=scores)


def choose(scores):
    if scores.shape[-1] != 4 or not np.isfinite(scores).all():
        raise ValueError("Require four finite scores")
    top = scores == scores.max(-1, keepdims=True)
    return top/top.sum(-1, keepdims=True)


def credit(weights, y):
    return (weights*y[:, None, :]).sum(-1)


def days(date, times, diff):
    np.testing.assert_array_equal(times, grid(date))
    daily = np.zeros((30, 2))
    indices = (times-BOUNDS[date][1])//h.e.DAY
    np.add.at(daily, indices, np.column_stack((diff, np.ones(len(times)))))
    np.testing.assert_array_equal(daily[:, 1], [47]+[48]*28+[47])
    return daily


def interval(blocks):
    rng = np.random.default_rng(707)
    total = np.zeros((10000, 2))
    for block in blocks:
        total += block[rng.integers(30, size=(10000, 30))].sum(1)
    return np.percentile(100*total[:, 0]/total[:, 1], [2.5, 97.5], method="linear").tolist()


def summary(scores, w, y):
    # Axes are close, method (three seeds then two controls), coin.
    hits = credit(w, y)
    net = hits[:, :3].mean(1)
    refs = dict(percentile=hits[:, 3], probability=hits[:, 4], uniform=y.mean(1))
    methods = {}
    for i, name in enumerate(METHODS):
        methods[name] = dict(hit=hits[:, i].mean(), share=w[:, i].mean(0).tolist(),
                             ties=int((w[:, i].max(1) < 1).sum()),
                             different=[int((w[:, i] != w[:, j]).any(1).sum())
                                        for j in range(len(METHODS))])
    loss = (scores[:, [0, 1, 2, 4]]-y[:, None, :])**2
    brier = dict(network=loss[:, :3].mean((0, 1)), probability=loss[:, 3].mean(0))
    return dict(n=len(y), methods=methods, network=net.mean(), uniform=y.mean(),
                fixed=y.mean(0).tolist(), share=w[:, :3].mean((0, 1)).tolist(),
                contribution_pp=(100*((w[:, :3].mean(1)-w[:, 3])*y).mean(0)).tolist(),
                gain_pp={k: 100*(net-v).mean() for k, v in refs.items()},
                brier={k: [*v, v.mean()] for k, v in brier.items()})


def check_hits(scores, y, result):
    for i, method in enumerate(METHODS):
        total = 0.
        for row, outcomes in zip(scores[:, i].tolist(), y.tolist(), strict=True):
            winners = [j for j, score in enumerate(row) if score == max(row)]
            total += sum(outcomes[j] for j in winners)/len(winners)
        np.testing.assert_allclose(result["methods"][method]["hit"], total/len(y),
                                   atol=1e-12, rtol=0)


def rank_assets(date, rows):
    for a in rows:
        np.testing.assert_array_equal(a["close_ms"], grid(date))
        np.testing.assert_array_equal(a["target_ms"], grid(date)+6*h.STEP)
    scores = np.stack([a["scores"] for a in rows], -1)
    weights = choose(scores)
    weights.setflags(write=False)
    y = np.stack([events(a["actual"], a["c"]) for a in rows], -1)
    return scores, weights, y


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before = hashes(h.DATA)
    root = source()
    models, size = replay(root)
    ROOT.mkdir(exist_ok=True)
    out = Path(mkdtemp(dir=ROOT, prefix="run-"))
    print(out, flush=True)
    p.write(out / "config.json", dict(protocol=Path("HH09.md").read_text(), bounds=BOUNDS,
            methods=METHODS, coins=COINS, classes=p.CLASSES, replay=size, hh07=root.name,
            torch=torch.__version__, numpy=np.__version__, polars=pl.__version__,
            source={f.name: digest(f) for f in Path(".").glob("*.py")}, before=before))
    rows = {d: [] for d in h.DATES}
    for symbol in COINS:
        frame = market(symbol)
        for d in h.DATES:
            row = forecast(frame, d, models[d])
            np.savez(out / f"{d}-{symbol}.npz", **row)
            rows[d].append(row)
    periods, blocks, parts = {}, [], []
    for d, assets in rows.items():
        scores, w, y = rank_assets(d, assets)
        np.savez(out / f"{d}-choices.npz", close_ms=grid(d), weights=w, events=y)
        hits = credit(w, y)
        blocks.append(days(d, assets[0]["close_ms"], hits[:, :3].mean(1)-hits[:, 3]))
        periods[d] = summary(scores, w, y)
        parts.append((scores, w, y))
    scores, w, y = (np.concatenate(a) for a in zip(*parts))
    if scores.shape != (5752, 5, 4) or y.size != 23008 or scores[:, :3].size != 69024:
        raise ValueError("Unexpected totals")
    pooled = summary(scores, w, y)
    check_hits(scores, y, pooled)
    ci = interval(blocks)
    wins = sum(bool(v["gain_pp"]["percentile"] > 0) for v in periods.values())
    promising = ci[0] > 0 and wins >= 3 and min(pooled["gain_pp"].values()) > 0
    thresholds = {d: [a["c"] for a in assets] for d, assets in rows.items()}
    p.write(out / "scores.json", dict(periods=periods, pooled=pooled, thresholds=thresholds,
            interval_pp=ci, wins=wins, promising=bool(promising)))
    after = hashes(h.DATA)
    p.write(out / "after.json", after)
    if before != after:
        raise ValueError("Prior files changed")
    runtime = dict(seconds=perf_counter()-start,
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    p.write(out / "runtime.json", runtime)
    print(runtime, len(after), "unchanged files")


if __name__ == "__main__":
    main()
