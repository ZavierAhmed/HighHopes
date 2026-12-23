"""HH-02. Run from the project root with .venv/bin/python experiment.py."""
import hashlib
import json
import platform
import resource
from time import perf_counter

import numpy as np
import polars as pl
import torch
from torch import nn

from pilot import DATA, START, STEP, SYMBOLS, validate

SOURCE = DATA / "um-5m-2025-06.parquet"
SHA = "d71debd333cb92a452d5d2b91c2d682c02779f618cb1be9fd78d6fd4144e7fab"
OUT = DATA / "hh02"
DAY = 288 * STEP
VAL, RESERVED = START + 20 * DAY, START + 25 * DAY
ETH = SYMBOLS.index("ETHUSDT")
WINDOW, HORIZON = 12, 6
SEEDS = (42, 123, 456)
BATCH, EPOCHS, LR = 64, 30, .001


def load_market():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected HH-01 SHA256")
    frame = pl.read_parquet(SOURCE)
    for symbol in SYMBOLS:
        print(validate(frame.filter(pl.col("symbol") == symbol), symbol))
    return frame


def partition(frame, start, stop):
    if not START <= start < stop <= RESERVED:
        raise ValueError("Outside experiment dates")
    return aligned_features(frame, start, stop)


def aligned_features(frame, start, stop):
    times = np.arange(start, stop, STEP)
    rows = frame.filter(pl.col("open_time").is_between(start, stop, closed="left"))
    features = []
    for symbol in SYMBOLS:
        f = rows.filter(pl.col("symbol") == symbol)
        if not np.array_equal(times, f["open_time"].to_numpy()):
            raise ValueError(f"Misaligned {symbol}")
        op, high, low, close, q, buy = f.select(
            "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"
        ).to_numpy().T
        imbalance = np.divide(2 * buy, q, out=np.ones_like(q), where=q != 0) - 1
        features.append(np.stack([np.log(close / op), np.log(high / low),
                                  np.log1p(q), imbalance], axis=1))
        if symbol == "ETHUSDT":
            prices = close.copy()
    return times, np.stack(features, axis=1), prices


def samples(part, mean, std, stride):
    times, raw, prices = part
    t = np.arange(WINDOW - 1, len(times) - HORIZON, stride)
    normalized = (raw - mean) / std
    x = normalized[t[:, None] + np.arange(1 - WINDOW, 1)]
    y = 100 * (prices[t + HORIZON] / prices[t] - 1)
    return torch.tensor(x, dtype=torch.float32), y, times[t] + STEP - 1


def prepare(frame, path):
    train = partition(frame, START, VAL)
    raw = train[1]
    std = raw.std(axis=0)
    np.savez(path, mean=raw.mean(axis=0), std=np.where(std == 0, 1., std))
    with np.load(path) as params:
        a = samples(train, **params, stride=1)
        b = samples(partition(frame, VAL, RESERVED), **params, stride=HORIZON)
    if (len(a[1]), len(b[1])) != (5743, 238):
        raise ValueError("Unexpected sample counts")
    return a, b


def inputs(x, model):
    if model == "A":
        x = x.clone()
        x[:, :, np.arange(len(SYMBOLS)) != ETH] = 0
    return x.flatten(1)


def network():
    return nn.Sequential(nn.Linear(240, 16), nn.ReLU(), nn.Linear(16, 1))


def train(x, y, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    losses = []
    for _ in range(epochs):
        total = 0.
        for idx in torch.randperm(len(x), generator=order).split(BATCH):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(x[idx]).flatten(), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append(total / len(x))
    return net, losses


@torch.no_grad()
def save_verify(net, x, path):
    predicted = net(x).flatten()
    torch.save(net.state_dict(), path)
    restored = network()
    restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if not torch.equal(predicted, restored(x).flatten()):
        raise ValueError("Reload mismatch")
    return predicted.double().numpy()


def baselines(train_y, n):
    return {"zero": np.zeros(n), "mean": np.full(n, train_y.mean())}


def metrics(y, p):
    diff = p - y
    mse = np.mean(diff ** 2)
    use = (y != 0) & (p != 0)
    accuracy = np.mean(np.sign(y[use]) == np.sign(p[use])) if use.any() else None
    return dict(mae=np.abs(diff).mean(), mse=mse, rmse=np.sqrt(mse),
                direction=accuracy, excluded=int((~use).sum()), actual=y.mean(),
                predicted=p.mean(), spread=p.std())


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frame = load_market()
    OUT.mkdir(exist_ok=True)
    (x, y, _), (v, actual, times) = prepare(frame, OUT / "normalization.npz")
    config = dict(sha256=SHA, symbols=SYMBOLS, seeds=SEEDS, window=WINDOW,
                  horizon=HORIZON, strides=[1, HORIZON], utc_ms=[START, VAL, RESERVED],
                  samples=[len(y), len(actual)], optimizer="Adam", loss="MSE",
                  architecture=str(network()), batch=BATCH, epochs=EPOCHS, lr=LR,
                  mask_A="zero non-ETH after standardization", device="cpu", threads=1,
                  python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__, polars=pl.__version__)
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    pred = baselines(y, len(actual))
    history = {}
    target = torch.tensor(y, dtype=torch.float32)
    for model in "AB":
        tx, vx = inputs(x, model), inputs(v, model)
        for seed in SEEDS:
            name = f"{model}{seed}"
            start = perf_counter()
            net, losses = train(tx, target, seed)
            seconds = perf_counter() - start
            history[name] = dict(seconds=seconds, losses=losses)
            pred[name] = save_verify(net, vx, OUT / f"{name}.pt")
            print(name, seconds, [losses[i] for i in (0, 9, 19, 29)], "reload OK")
    pl.DataFrame(dict(close_time_ms=times, actual=actual, **pred)).write_parquet(
        OUT / "validation.parquet")
    scores = {k: metrics(actual, p) for k, p in pred.items()}
    for model in "AB":
        runs = [scores[f"{model}{s}"] for s in SEEDS]
        for label, fn in [("mean", np.mean), ("std", np.std)]:
            scores[model + label] = {k: fn([r[k] for r in runs]) for k in runs[0]}
    for name, row in scores.items():
        if name.endswith("std"):
            continue
        for ref in ("zero", "mean", "Amean"):
            row["gain_vs_" + ref] = 100 * (1 - row["mae"] / scores[ref]["mae"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("Peak KiB", peak, "training seconds", sum(h["seconds"] for h in history.values()))
    print(pl.DataFrame([dict(run=k, **r) for k, r in scores.items()], infer_schema_length=None)
          .select(pl.all()).write_csv())
    (OUT / "results.json").write_text(json.dumps(
        dict(scores=scores, training=history, peak_kib=peak), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
