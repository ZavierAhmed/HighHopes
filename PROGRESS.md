# HH-01 completed 2026-12-23

Run from the project root with Python 3.14.4 and Polars 2.2.0.
Dependencies are pinned in requirements.txt. The existing environment was ready.

- Run the pipeline with `.venv/bin/python pilot.py`.
- Run offline tests with `.venv/bin/python -m unittest -vb`.

## Decisions

Keep Binance USD-M monthly ZIPs and .CHECKSUM files under data/raw.
Compare SHA256 against the saved manifest on every run. Cached manifests
are trusted locally and upstream revisions are not checked automatically.
Read the single CSV directly from each ZIP. Store UTC Unix milliseconds
and trade counts as Int64, prices and volumes as Float64, and symbol as
String. The Binance ignore field is omitted. The June window includes
2025-06-01 00:00 UTC and excludes 2025-07-01 00:00 UTC.

Check the exact open-time grid, source order, inclusive close timestamps,
symbol, nulls, finite values, positive OHLC prices and their relationships,
and nonnegative volumes and trades. Replace data/um-5m-2025-06.parquet
only after all symbols validate and Parquet reads back equal to the input.
If a run fails, any previous output remains in place.

## Actual results

Sandbox DNS blocked the initial checksum probe. Approved network access
resolved it. Run 1 downloaded all five ZIPs and official manifests.
Run 2 reused all five locally. Both returned the following results.

| Symbol | Rows | Missing | Duplicate | SHA256 both runs |
|---|---:|---:|---:|---|
| BTCUSDT | 8640 | 0 | 0 | pass |
| ETHUSDT | 8640 | 0 | 0 | pass |
| SOLUSDT | 8640 | 0 | 0 | pass |
| BNBUSDT | 8640 | 0 | 0 | pass |
| XRPUSDT | 8640 | 0 | 0 | pass |

Both runs matched the expected 43,200 rows. Independent sha256sum checks
passed for all ZIPs. Both Parquet files had SHA256
`d71debd333cb92a452d5d2b91c2d682c02779f618cb1be9fd78d6fd4144e7fab`.
Disk allocation was 3,520 KiB under data, including 1,884 KiB raw
and 1,632 KiB Parquet plus directory overhead.

Offline unittest ran 7 tests in 0.014 seconds, all passing. Synthetic
frames and mocked downloads cover invalid data, cache reuse, corruption
and manifest mismatch. No outstanding HH-01 work. HH-02 has not started.

# HH-02 completed 2026-12-23

## Reproduction

Python 3.14.4 on Linux. The existing virtual environment already contained
all dependencies. To install the same direct dependencies in a prepared venv
and run from the project root, use the following commands.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
.venv/bin/python experiment.py
.venv/bin/python -m unittest -vb
```

NumPy 2.5.5, Polars and polars-runtime-32 2.2.0, PyTorch 2.16.0+cpu.
Installation commands were not needed or tested here. Do not rerun pilot.py
to reproduce this experiment. The original SHA256 above matched before and
after training. All five ZIP hashes passed and the parsed schema and values
matched Parquet exactly. All 43,200 rows passed HH-01 checks on the shared
8,640-point grid. No download or dataset rewrite occurred.

## Protocol

Only integrity checks covered June 26–30. Each symbol was aligned to the
same UTC grid separately in June 1–20 and June 21–25. Features in order
were log(close/open), log(high/low), log1p(quote volume) and twice the
taker buy quote fraction minus one (zero for zero volume). Standardize by
symbol and feature using each of 5,760 training candles once, population SD,
unit divisor for constant inputs. Reload these statistics for both splits.
Flatten oldest first in pilot.SYMBOLS order. Zero non-ETH features after
normalization for A. B uses all five symbols.

At close t use t−11 through t to predict 100 × (ETH close at t+6 / ETH
close at t − 1), in percentage points. Each partition starts at local
index 11 and ends by index N−7. Training yielded 5760−17 = 5743 samples.
Validation yielded floor((1440−18)/6)+1 = 238, with six bars between
forecasts. Last validation target was June 25 at 23:59:59.999 UTC.

Both models used 240 → 16 ReLU → 1 linear, 3,873 trainable parameters.
A has 48 active input positions. Reset Torch initialization and a separate
shuffle generator to each paired seed. One CPU thread, deterministic Torch,
Adam 0.001, MSE, batches of 64 including a final partial batch, 30 epochs.
No selection or tuning. Training took 2.137 s total including optimizer
setup, excluding data preparation and evaluation. Process peak measured
through evaluation was 541,228 KiB (528.5 MiB).

## Training MSE by epoch

Sample-weighted batch losses before each update, in squared percentage points.

| Run | Seconds | 1 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|---:|
| A42 | .362 | .237932 | .214082 | .204201 | .196686 |
| A123 | .362 | .230797 | .213481 | .203933 | .198786 |
| A456 | .361 | .229648 | .210999 | .201179 | .194521 |
| B42 | .352 | .248307 | .175151 | .136932 | .116339 |
| B123 | .351 | .255921 | .170808 | .136238 | .116671 |
| B456 | .350 | .243313 | .174982 | .132523 | .110551 |

## Validation

Actual mean +0.003818 pp for every run (across-seed SD zero). Units are
pp except MSE in pp² and sign accuracy in percent. Exclude any zero actual
or prediction for accuracy only. All 238 were excluded for zero and none
for other runs. All SDs use population denominators. Aggregate rows describe
individual run metrics. Positive final columns show percent higher MAE.

| Run | MAE | MSE | RMSE | Sign % | Pred mean | Pred SD | vs zero | vs train mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero | .443247 | .503669 | .709697 | — | 0 | 0 | 0 | .011 |
| Train mean | .443197 | .503714 | .709728 | 50.84 | −.003900 | 0 | −.011 | 0 |
| A42 | .487251 | .576957 | .759577 | 47.48 | .020490 | .191985 | 9.93 | 9.94 |
| A123 | .480733 | .549990 | .741613 | 44.54 | .015843 | .215271 | 8.46 | 8.47 |
| A456 | .494112 | .591705 | .769223 | 47.48 | .057921 | .228036 | 11.48 | 11.49 |
| A mean | .487365 | .572884 | .756805 | 46.50 | .031418 | .211764 | 9.95 | 9.97 |
| A SD | .005463 | .017272 | .011441 | 1.39 | .018836 | .014925 | | |
| B42 | .524220 | .607851 | .779648 | 50.00 | −.037647 | .346418 | 18.27 | 18.28 |
| B123 | .523145 | .577551 | .759968 | 54.62 | −.051492 | .412098 | 18.03 | 18.04 |
| B456 | .525040 | .634093 | .796299 | 47.90 | .060451 | .343084 | 18.45 | 18.47 |
| B mean | .524135 | .606498 | .778638 | 50.84 | −.009563 | .367200 | 18.25 | 18.26 |
| B SD | .000776 | .023103 | .014850 | 2.81 | .049829 | .031777 | | |

B increased mean MAE by 0.036769 pp (7.54%) versus A. Both lost to both
constants on every seed. Lower training loss alongside worse validation
errors is consistent with overfitting. Five validation days and three
initializations cannot establish significance, profitability or generality.

## Verification

All 7 original tests passed before changes. All 14 offline tests passed
afterward in 0.380 s. Synthetic future price changes altered the target
while leaving earlier inputs identical. Omitting the entire reserved period
produced identical samples. Independent direct ETH slices matched every
validation target. All six state dictionaries reproduced predictions exactly
at save time and again in a fresh process against validation.parquet.
Ignored data/hh02/ contains these files, config.json, normalization.npz and
results.json with all epoch losses, timings and scores. JSON gain fields
use positive for improvement, the opposite sign from the deterioration table.
HH-02 ends here.

# HH-03 completed 2026-12-23

**June 26–30, 2025 UTC is consumed test data for all future development.**
Run `.venv/bin/python evaluate.py` to reproduce the frozen comparison.
The HH-02 date guard remains in place. Shared aligned_features contains
the original feature code. Reused samples, inputs, network and metrics.
Loaded normalization.npz unchanged and copied the original constant
−0.0039004204614615993 pp from validation.parquet's mean column.

Before testing, all 14 original tests passed (0.372 s), followed by all
20 offline tests (0.389 s). Only the original synthetic regression test
trained temporary networks. Strict CPU reload, eval mode, disabled parameter
gradients and inference_mode reproduced all 1,428 validation predictions
exactly along with times, targets, constants and core scores. No optimizer
or training in evaluate.py. All parameters matched loaded states after
each forward pass. SHA256 checks before and after matched for HH-01 and
all ten HH-02 files. The local pre-run manifest is data/hh03/inputs.sha256.
Also saved config.json, results.json and testing.parquet there. Parquet
readback passed and Git ignores all four files.

Each of five symbols had 1,440 aligned candles from June 26 inclusive to
July 1 exclusive. All runs shared 238 windows of 12 candles at stride six.
First forecast June 26 00:59:59.999 UTC, last target June 30 23:59:59.999.
Direct ETH close slices verified all six-step targets. Evaluation through
configuration output took 0.346 s with 527,848 KiB peak RSS. Whole process
including startup took 1.15 s with 527,976 KiB peak RSS.

## Testing

Mean actual +0.010675 pp throughout (seed SD zero). No zero actuals.
Exclude either zero sign from direction only. Units follow HH-02.
Means and population SDs summarize three separate runs without ensembling.

| Run | MAE | MSE | RMSE | Sign % | Correct | Incorrect | Excluded | Pred mean | Pred SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.227894 | 0.116055 | 0.340668 | — | 0 | 0 | 238 | 0 | 0 |
| mean | 0.228000 | 0.116153 | 0.340813 | 49.16 | 117 | 121 | 0 | -0.0039 | 0 |
| A42 | 0.248162 | 0.133919 | 0.365949 | 46.64 | 111 | 127 | 0 | 0.001048 | 0.116969 |
| A123 | 0.262091 | 0.139838 | 0.373949 | 51.68 | 123 | 115 | 0 | -0.041116 | 0.127704 |
| A456 | 0.248557 | 0.129068 | 0.359261 | 52.94 | 126 | 112 | 0 | 0.000272 | 0.129038 |
| B42 | 0.318368 | 0.188195 | 0.433814 | 52.52 | 125 | 113 | 0 | 0.038811 | 0.28952 |
| B123 | 0.342470 | 0.215679 | 0.464412 | 56.30 | 134 | 104 | 0 | -0.110262 | 0.319178 |
| B456 | 0.310631 | 0.183693 | 0.428594 | 48.74 | 116 | 122 | 0 | -0.002829 | 0.280807 |
| Amean | 0.252936 | 0.134275 | 0.366386 | 50.42 | 120 | 118 | 0 | -0.013265 | 0.12457 |
| Astd | 0.006475 | 0.004404 | 0.006004 | 2.72 | 6.480741 | 6.480741 | 0 | 0.019696 | 0.005402 |
| Bmean | 0.323823 | 0.195856 | 0.442274 | 52.52 | 125 | 113 | 0 | -0.02476 | 0.296502 |
| Bstd | 0.013558 | 0.014137 | 0.015799 | 3.09 | 7.348469 | 7.348469 | 0 | 0.062804 | 0.016425 |

## MAE comparisons

Positive percentages indicate higher error relative to the named reference.
The last two columns use the testing baselines.

| Run | Validation | Test | Change % | Test vs zero % | Test vs train mean % |
|---|---:|---:|---:|---:|---:|
| zero | 0.443247 | 0.227894 | -48.585 | +0.000 | -0.046 |
| mean | 0.443197 | 0.228000 | -48.556 | +0.046 | +0.000 |
| A42 | 0.487251 | 0.248162 | -49.069 | +8.893 | +8.843 |
| A123 | 0.480733 | 0.262091 | -45.481 | +15.005 | +14.952 |
| A456 | 0.494112 | 0.248557 | -49.696 | +9.067 | +9.016 |
| B42 | 0.524220 | 0.318368 | -39.268 | +39.700 | +39.635 |
| B123 | 0.523145 | 0.342470 | -34.536 | +50.276 | +50.206 |
| B456 | 0.525040 | 0.310631 | -40.837 | +36.305 | +36.242 |
| Amean | 0.487365 | 0.252936 | -48.101 | +10.988 | +10.937 |
| Bmean | 0.524135 | 0.323823 | -38.218 | +42.093 | +42.028 |

Both constants again beat every checkpoint. Zero narrowly overtook the
training mean. B lost to A on all paired seeds. Its mean MAE penalty rose
from 7.54% to 28.03% (+0.070887 pp on test). B retained higher mean sign
accuracy, with a reversal for seed 456. Smaller absolute returns accompanied
lower errors across all methods, including zero. Five days and three seeds
support descriptive comparisons only. No inference of significance,
profitability or general market predictability. HH-03 ends here.

## Public baseline preparation

Initial local main had no commits or remotes. The target returned no refs.
Reviewed all source and documentation, extended ignore rules and separated
the pinned CPU wheel from PyPI dependencies. All 20 offline tests passed
in 0.389 s. Five archive checks and the HH-03 input manifest passed.
Captured local hashes for all 25 existing data files for comparison.

# HH-04 historical expansion

Published the reviewed HH-01 through HH-03 baseline to main. The sandbox
initially blocked GitHub DNS. With approved network access, git ls-remote
confirmed main at `645395fc04095582bc7484bfdee453ea8dc69375`.
HH-04 work is isolated on feature/hh-04-historical-expansion. For future
explicitly authorized deliveries use separate branches, review staged
files and verify the pushed SHA against GitHub.

## Decisions and reproduction

Run `.venv/bin/python historical.py` twice, then
`.venv/bin/python -m unittest -vb`. Use --refresh for an explicit upstream
checksum comparison. The default rerun verifies cached ZIPs against saved
official checksums without network traffic. A changed checksum fails closed
and leaves the prior ZIP and checksum intact. Each invocation replaces the
manifest for its requested range. Use the manifest and successful exit
together. An interrupted process can leave the previous manifest in place.

Process one symbol-month at a time, preserving all twelve source fields.
Share pilot ZIP, schema and validation logic with strict pilot defaults.
Compare each ordered UTC grid with its peers and adjacent months, and
reject invalid taker volumes. Save monthly Parquet only after validation
and readback. Report absent open times as UTC milliseconds. No filling,
training or model changes. The existing offline determinism test exercises
temporary synthetic networks. June 26–30, 2025 remains consumed and July
2025 onward remains reserved.

## Live results

Acquisition ran separately through archives.obtain while implementation
continued. The serial pass took 271.759 s with 78,648 KiB peak RSS.
Fetched 180 official checksum files and 175 ZIPs, reusing all five June
pilot archives after comparing fresh checksums. No retries, market network
failures or revisions. Verified subsets during acquisition. Afterward,
two full historical.py runs each rehashed all 180 cached ZIPs without
network calls, rebuilt every partition and produced identical manifest
SHA256 `a9fa325ad569185c701c05e0efa7e4399d9a7805088dbdc02e014300afba8b2d`.

| Full run | Cache seconds | Processing seconds | Peak RSS KiB |
|---|---:|---:|---:|
| 1 | 0.040 | 1.271 | 199540 |
| 2 | 0.039 | 1.264 | 204184 |

All 180 independent sha256sum checks passed. Rehashed each Parquet against
the manifest and independently compared each concatenated timestamp column
with the complete UTC range. Each of BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT
and XRPUSDT had 315,648 unique candles for 36 months (1,096 days).
Total 1,578,240. Zero missing or duplicate observations, all 175 month
transitions continuous and all five grids identical. June matched all
43,200 pilot rows and the original ZIP records including the ignore field.

Logical bytes under data/historical totaled 132,455,477 including
67,239,172 ZIP, 16,020 checksum, 65,097,513 Parquet and 102,772 manifest.

## Offline checks

41 tests passed in 0.445 s, including all 20 regressions and 21 synthetic
historical tests. A temporary pilot rebuild reproduced the frozen SHA256.
All 25 original file hashes and the HH-03 input manifest still matched.
No fresh dependency installation was attempted. pip check passed in the
existing environment. Only 5m was validated against live archives.

## HH-04A historical integrity correction

On 63c49ca, three offline cases changed valid synthetic closes from 2
to 1.5. With missing, empty or malformed checksums all three returned
complete and replaced both files. The guard now records the conflicting
checksum before any replacement. All 44 tests passed including blocked
retries and recovery via refresh with the original checksum. The real
cache run reused 180 ZIPs and verified 1,578,240 candles. The HH-04
manifest SHA256 above and all 572 preexisting data file hashes matched.
