# High Hopes

Research into whether relationships across cryptocurrencies can improve
return forecasts. The eventual goal is 100+ assets and an 8 GB VRAM budget.
Development uses Ubuntu 26.04, Ryzen 5 9600X, 16 GB RAM and CPU only.

## Reproduce in a fresh checkout

Create .venv with CPython 3.14.4 and pip. Install the pinned packages first,
then the CPU build from the PyTorch index.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -r requirements-cpu.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest -vb
```

The test_*.py suites run offline. The following commands are ordered for
a new workspace. They write local outputs under ignored data/. Preserve
existing experiment directories before reproducing in a separate checkout.

```sh
.venv/bin/python pilot.py
.venv/bin/python experiment.py
.venv/bin/python evaluate.py
```

- HH-01 downloads and checks five Binance USD-M perpetual futures ZIPs
  in data/raw and writes um-5m-2025-06.parquet. BTC, ETH, SOL, BNB and XRP
  against USDT shared 8,640 five-minute UTC bars each, 43,200 total,
  with no missing or duplicate bars. Training requires the original file hash.
- HH-02 saves normalization, six CPU checkpoints and validation results
  in data/hh02. Models predict ETH's next 30-minute return using one hour
  of ETH alone (A) or all five markets (B). June 1–20 trained the models.
- HH-03 reloads those checkpoints, verifies validation predictions and
  writes frozen evaluation results under data/hh03. June 26–30, 2025 UTC
  is consumed test data.

## Results

Mean absolute error in percentage points, averaged over three seeds for A and B.

| June 2025 | Zero | Training mean | A | B |
|---|---:|---:|---:|---:|
| Validation 21–25 | .443247 | .443197 | .487365 | .524135 |
| Test 26–30 | .227894 | .228000 | .252936 | .323823 |

Every checkpoint lost to both constants. Adding markets increased average
test error by 28.03% versus ETH alone. Each evaluation window contains
only 238 forecasts. These results establish no profitable strategy.
See [PROGRESS.md](PROGRESS.md) for the protocol and per-seed results.
