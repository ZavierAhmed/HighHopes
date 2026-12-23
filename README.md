# High Hopes

Research into whether relationships across cryptocurrencies can improve
return forecasts. The eventual goal is 100+ assets and an 8 GB VRAM budget.
Development uses Ubuntu 26.04, Ryzen 5 9600X, 16 GB RAM and CPU only.

## Reproduce in a fresh checkout

Create .venv with CPython 3.14.4 and pip (for example, with uv as below).
Install the pinned packages first,
then the CPU build from the PyTorch index.

```sh
uv venv --python 3.14.4 --seed .venv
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

## HH-04 historical collection

Run from the project root. Default coverage is July 2022 through June 2025
inclusive for the five pilot contracts. January 2026 onward is reserved for
independent evaluation. The consumed June test window remains in the data.

```sh
.venv/bin/python historical.py
.venv/bin/python historical.py
```

For a subset use, for example,
`.venv/bin/python historical.py --symbols BTCUSDT ETHUSDT --start 2024-02 --end 2024-04 --interval 5m`.
The end month is exclusive. Accepted intervals are 1m, 3m, 5m, 15m, 30m
and 1h. Live validation here covers 5m only.

- archives.py enumerates monthly Binance USD-M klines. It downloads serially
  with a 45-second socket timeout and up to four attempts for transient
  errors. Rerun after interruption to reuse completed downloads. Cached
  checksums are trusted locally. Use `--refresh` to fetch official checksums
  again and detect revisions. A disagreement blocks that file and preserves
  the incoming checksum beside the original for investigation.
- historical.py verifies every ZIP and rebuilds monthly Parquet under
  data/historical/processed. Each file includes symbol and all 12 source
  fields, with pilot column names and UTC Unix milliseconds. The raw ZIPs
  and checksum files live in data/historical/raw. Matching June ZIPs are
  copied from the pilot cache when available.
- data/historical/manifest.json describes the latest requested range.
  Check the exit status and complete flag before using it. Failed entries
  report errors. For readable candles, missing_ms lists absent grid times.
  A missing archive has unknown observations. Existing partitions from
  other runs may remain on disk. June comparisons require the local pilot
  Parquet and otherwise report unavailable.

Both complete runs verified 180 archives and 1,578,240 candles, 315,648
per symbol. No gaps, duplicates, month breaks or alignment differences
were found. All 43,200 June records matched the pilot.

HH-04A also protects cached ZIPs when no usable prior checksum exists.
A conflicting official hash leaves ZIP and Parquet intact, records
.CHECKSUM.revision and marks the collection incomplete. Investigate and
use --refresh to recover when the official hash matches the cached bytes.

## HH-05 training history

Run `.venv/bin/python history_experiment.py` with the complete pinned
HH-04 collection. This offline command requires data/hh05 to be absent
and creates it for configuration, per-period statistics, checkpoints,
losses, predictions, scores and measurements. Keep existing outputs in
place and use a separate checkout for reproduction.

Four CPU workers independently evaluate 30 UTC days starting on July 1
and October 1, 2024 and January 1 and April 1, 2025. Each fits fresh
HH-02 models on the preceding 20 or 730 calendar days. A masks non-ETH
features after normalization. B uses all five markets. Both allocate
3,873 parameters. A masks 192 of 240 positions, disabling 192 × 16 = 3,072
weights. That leaves 801 connected parameters including both layers’ biases.
Each seed uses the same initial
weights and paired shuffle order for equal training lengths.

|Model|Pooled MAE ± seed SD (pp)|Change vs zero|Periods beating zero by mean MAE|
|---|---:|---:|---:|
|A-Short|0.351465 ± 0.001163|+6.99%|0/4|
|A-Long|0.329413 ± 0.000717|+0.28%|0/4|
|B-Short|0.420579 ± 0.005546|+28.03%|0/4|
|B-Long|0.332745 ± 0.000105|+1.29%|0/4|

Long history reduced MAE by 6.27% for A and 20.88% for B. Both remained
above zero (0.328495 pp) and the 730-day median (0.328456 pp). Adding
markets increased long-history error by 1.01%. Fixed epochs gave long
runs 36.5 times as many updates, so the history effect cannot be isolated.
These development periods establish neither significance nor profitability.
See [all runs and baselines](PROGRESS.md#detailed-scores).

## HH-06 selective forecasts

Run `.venv/bin/python selective.py` offline with the successful HH-05 run
and verified historical cache in place. Each invocation creates a fresh
data/hh06/run-* directory with input hashes and rules in config.json,
selected close times in selected.json and scores in results.json.

Above the trailing 336-forecast 90th percentile of absolute magnitude,
A-Long gained 0.008411 pp in mean signed move over eligible forecasts.
Only seed 42 improved. B-Long gained 0.034232 pp but lagged always-up on
the same closes. See [development results](PROGRESS.md#hh-06-selective-forecasts).

## HH-07 ETH probabilities

Run `.venv/bin/python probabilities.py` offline with the existing CPU
environment, HH-04 cache and successful data/hh05 forecasts. Each run
checks the activity benchmark before training and creates a fresh ignored
data/hh07/run-* folder with config, input hashes, training statistics,
losses, checkpoints, predictions, scores, runtime and final hashes.

Across 5,752 development forecasts per seed the network reduced direction
error slightly (0.340548 versus 0.341175 for activity alone) and improved
large-move Brier more consistently (0.197408 versus 0.203159). October
missed the direction comparison. See [protocol and results](PROGRESS.md#hh-07-eth-probabilities).

## HH-08 ETH forward test

[Protocol and reproduction](HH08.md) cover the separate acquisition
(`.venv/bin/python forward_data.py`) and offline evaluation
(`.venv/bin/python forward.py`) in a fresh workspace with pinned history.
HH-08 consumed all six ETH months from July through December 2025.
January 2026 onward remains reserved. Preserve the original run.

Across 8,628 distinct closes, direction loss averaged 0.273095 against
0.272729 for activity alone. Only August and September improved.
Dependable directional improvement was not established. Large-move
Brier improved in all six months (0.175847 vs 0.180228 pooled).
See [results and limitations](PROGRESS.md#hh-08-eth-forward-test).

## HH-09 frozen asset ranking

Run `.venv/bin/python ranking.py` offline from the project root with
the existing CPU environment, pinned HH-04 cache and original HH-07
run. Each invocation verifies ETH replay and saves hashes, configuration,
thresholds, predictions, choices, scores and runtime under a fresh
ignored data/hh09/run-* directory. No training or downloads.

On 5,752 shared development closes, the frozen ETH model picked a
large mover among BTC, SOL, BNB and XRP 36.86% of the time. Historical
range percentile hit 37.59%. The paired difference was −0.73 percentage
points (descriptive 95% interval −1.29 to −0.17). Only April favored
the network. Evidence for better ranking was insufficient.
See the [protocol](HH09.md) and [results](PROGRESS.md#hh-09-frozen-asset-ranking).

## HH-10 relative returns

Can one shared model predict which of two coins has the higher signed
30-minute return? Across 5,752 development closes the network scored
50.8992% and the linear control 50.9446%. The paired gain was −0.0454
percentage points (descriptive 95% interval −0.5604 to +0.4717).
Ranking the previous hour's returns in reverse scored 52.0022%.
The network failed the prespecified criteria for independent testing.

Reproduce offline with `.venv/bin/python relative.py` from the project
root in a separate checkout with the pinned HH-04 cache and CPU environment.
No HH-07 or HH-09 outputs are needed. The command creates a fresh ignored
data/hh10/run-* directory with the source commit, hashes, configuration,
training statistics, weights, losses, predictions, returns and results.
See the [frozen protocol](HH10.md) and [full results](PROGRESS.md#hh-10-relative-returns).
