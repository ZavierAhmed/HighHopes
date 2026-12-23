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
A has 48 active input positions. Its mask disables 192 × 16 = 3,072 weights,
leaving 801 connected parameters including both biases. Reset Torch initialization and a separate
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

# HH-05 training history comparison

The verified base was 63c49ca0eaa5f82de3c84798052c4016e74c832e.
HH-04A was pushed and checked at 91f393f0046090a00236325cd00da915e5ea2843
before HH-05. Run `.venv/bin/python history_experiment.py` as in README.

## Development protocol

Each worker checked the pinned HH-04 manifest, exact 180-file inventory,
verified status, metadata, processed bytes and the common five-minute
UTC grid from July 2022 through June 2025. Five symbols each supplied
36 months and 315,648 candles, totaling 1,578,240. No market downloads.
The full collection was checked for integrity. Model inputs and targets
ended before May 2025. June 26–30 remains consumed and July 2025 onward
remains reserved for independent evaluation.

All dates below are UTC, start inclusive and end exclusive. Both training
windows end at evaluation start. Dates were fixed before fitting.

|Short start|Long start|Evaluation start|Evaluation end|
|---|---|---|---|
|2024-06-11|2022-07-02|2024-07-01|2024-07-31|
|2024-09-11|2022-10-02|2024-10-01|2024-10-31|
|2024-12-12|2023-01-02|2025-01-01|2025-01-31|
|2025-03-12|2023-04-02|2025-04-01|2025-05-01|

Reused the HH-02 features, zero-volume handling, masking, network,
sampling and training functions unchanged. Each history uses its own
training-only population statistics over unique candles. Training starts
at local forecast index 11 with stride one and ends at N−7. Evaluation
starts independently at 11 with stride six and ends at N−7. Every final
target closes one millisecond before its partition ends. The training
counts are 5,760−17 = 5,743 and 210,240−17 = 210,223. Evaluation yields
(8,640−18)/6+1 = 1,438 forecasts. Baselines use training targets only.

Each seed resets both initialization and shuffle generators. The fixed
30 epochs produced 2,700 and 98,550 observed Adam steps per run, counting
partial batches. This compares complete configurations. More updates,
different normalization and changing market conditions accompany longer
coverage. Later training windows may include earlier evaluation dates.
The four evaluation periods do not overlap. Seed variation describes
initialization and shuffling on shared observations. No ensembling,
selection, tuning, profitability claim or significance inference.

Long reduced pooled mean MAE versus short by 6.27% for ETH alone and
20.88% for all five markets. B exceeded A by 19.66% for short and 1.01%
for long. No configuration beat zero on seed mean MAE in any period.
A-Long beat zero in 4 of 12 individual runs. All four pooled seed means
lost to all five constants. The lowest baseline MAE was 0.328456 pp
for the long median versus 0.328495 pp for zero.

## Execution and verification

An initial pass completed all fits and checkpoint checks but failed to
serialize NumPy integer win counts. Saved its outputs in ignored
data/hh05-first. Converted counts to native integers, added per-period
loss persistence and repeated the same fixed 48 runs to recover losses.
Only the repeat is reported. The two passes represent the same experiment.

Configuration and all four prediction files matched byte for byte.
The complete repeat took 92.614 s from main through scoring, including
357.203 summed fit seconds across four workers. Peak summed RSS sampled
about every 0.2 s was 5.30 GiB including shared pages counted per process.
Individual worker high-water marks were 1,427,644, 1,428,552, 1,428,528
and 1,429,484 KiB. All 48 checkpoints reproduced predictions exactly on
reload and again in a fresh process using saved normalization. Direct
ETH slices verified target values, timestamps and baseline inputs.
Recomputing the summary from saved Parquet matched every score and count.

All 52 offline tests passed. Mutating a future target candle changed its
label while leaving its input and the complete training samples and
statistics unchanged. Mutations just outside the short and evaluation
windows did not affect their labels. All 572 previous file hashes matched.
Full local results under data/hh05 include all 30 losses per run.

## Detailed scores

Each period has 1,438 observations. Pooled rows use 5,752 per seed.
Means and population SDs summarize seed metrics. A dash means direction
is undefined. Exclude either zero sign for direction only. Units are pp,
pp² for MSE and percent for direction. Counts are correct, incorrect and
excluded. P and Y denote predictions and actual returns.

### Pooled

|Run|MAE|MSE|RMSE|Sign %|Right|Wrong|Excluded|P mean|P SD|Y mean|Y SD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|zero|0.328495|0.253348|0.503337|—|0|0|5752|0.000000|0.000000|-0.000293|0.503337|
|mean-Short|0.328660|0.253403|0.503391|49.34|2836|2912|4|-0.003280|0.008162|-0.000293|0.503337|
|median-Short|0.328488|0.253380|0.503368|50.40|2897|2851|4|0.003381|0.005072|-0.000293|0.503337|
|A-Short-42|0.350040|0.282166|0.531193|50.28|2890|2858|4|-0.008693|0.176305|-0.000293|0.503337|
|A-Short-123|0.351465|0.282244|0.531266|50.24|2888|2860|4|-0.006222|0.177725|-0.000293|0.503337|
|A-Short-456|0.352889|0.283718|0.532652|49.48|2844|2904|4|-0.009951|0.176457|-0.000293|0.503337|
|B-Short-42|0.416673|0.373058|0.610785|50.47|2901|2847|4|-0.038655|0.340251|-0.000293|0.503337|
|B-Short-123|0.428422|0.410783|0.640923|49.76|2860|2888|4|-0.067294|0.377467|-0.000293|0.503337|
|B-Short-456|0.416642|0.366222|0.605163|50.59|2908|2840|4|-0.022813|0.329296|-0.000293|0.503337|
|mean-Long|0.328471|0.253363|0.503352|50.71|2915|2833|4|0.003038|0.001278|-0.000293|0.503337|
|median-Long|0.328456|0.253363|0.503352|50.71|2915|2833|4|0.003570|0.000454|-0.000293|0.503337|
|A-Long-42|0.328726|0.253032|0.503023|51.06|2935|2813|4|0.003060|0.044662|-0.000293|0.503337|
|A-Long-123|0.330402|0.256842|0.506795|51.74|2974|2774|4|0.001495|0.061581|-0.000293|0.503337|
|A-Long-456|0.329112|0.254898|0.504875|50.49|2902|2846|4|0.005563|0.056671|-0.000293|0.503337|
|B-Long-42|0.332665|0.258321|0.508253|49.51|2846|2902|4|0.008165|0.069742|-0.000293|0.503337|
|B-Long-123|0.332894|0.258364|0.508295|50.64|2911|2837|4|-0.000713|0.079441|-0.000293|0.503337|
|B-Long-456|0.332676|0.260113|0.510013|50.96|2929|2819|4|-0.004045|0.083937|-0.000293|0.503337|
|A-Short-mean|0.351465|0.282709|0.531703|50.00|2874|2874|4|-0.008288|0.176829|-0.000293|0.503337|
|A-Short-sd|0.001163|0.000714|0.000671|0.37|21.23|21.23|0|0.001549|0.000637|0.000000|0.000000|
|A-Long-mean|0.329413|0.254924|0.504898|51.10|2937|2811|4|0.003373|0.054305|-0.000293|0.503337|
|A-Long-sd|0.000717|0.001555|0.001540|0.51|29.43|29.43|0|0.001675|0.007107|0.000000|0.000000|
|B-Short-mean|0.420579|0.383354|0.618957|50.27|2889.67|2858.33|4|-0.042921|0.349005|-0.000293|0.503337|
|B-Short-sd|0.005546|0.019595|0.015701|0.37|21.17|21.17|0|0.018408|0.020617|0.000000|0.000000|
|B-Long-mean|0.332745|0.258933|0.508854|50.37|2895.33|2852.67|4|0.001136|0.077707|-0.000293|0.503337|
|B-Long-sd|0.000105|0.000835|0.000820|0.62|35.65|35.65|0|0.005153|0.005923|0.000000|0.000000|

### 2024-07-01

|Run|MAE|MSE|RMSE|Sign %|Right|Wrong|Excluded|P mean|P SD|Y mean|Y SD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|zero|0.286648|0.184690|0.429755|—|0|0|1438|0.000000|0.000000|-0.002466|0.429748|
|mean-Short|0.286767|0.184696|0.429763|49.37|710|728|0|-0.005973|0.000000|-0.002466|0.429748|
|median-Short|0.286734|0.184688|0.429754|49.37|710|728|0|-0.004688|0.000000|-0.002466|0.429748|
|A-Short-42|0.300404|0.203220|0.450799|52.09|749|689|0|-0.011733|0.134574|-0.002466|0.429748|
|A-Short-123|0.304445|0.203972|0.451633|50.70|729|709|0|0.016820|0.135665|-0.002466|0.429748|
|A-Short-456|0.302358|0.205492|0.453313|51.46|740|698|0|-0.001722|0.135431|-0.002466|0.429748|
|B-Short-42|0.361538|0.269256|0.518899|52.71|758|680|0|0.013715|0.298765|-0.002466|0.429748|
|B-Short-123|0.357792|0.255762|0.505730|51.11|735|703|0|0.030216|0.266232|-0.002466|0.429748|
|B-Short-456|0.380657|0.294184|0.542388|50.42|725|713|0|0.001595|0.309223|-0.002466|0.429748|
|mean-Long|0.286614|0.184731|0.429803|50.63|728|710|0|0.004408|0.000000|-0.002466|0.429748|
|median-Long|0.286617|0.184717|0.429787|50.63|728|710|0|0.003282|0.000000|-0.002466|0.429748|
|A-Long-42|0.287064|0.184975|0.430087|51.04|734|704|0|-0.000031|0.028939|-0.002466|0.429748|
|A-Long-123|0.286601|0.184822|0.429910|50.97|733|705|0|-0.001603|0.041622|-0.002466|0.429748|
|A-Long-456|0.286915|0.185220|0.430372|50.56|727|711|0|0.010787|0.047416|-0.002466|0.429748|
|B-Long-42|0.291332|0.188365|0.434011|49.03|705|733|0|0.008539|0.060558|-0.002466|0.429748|
|B-Long-123|0.290888|0.187314|0.432798|50.49|726|712|0|-0.005802|0.065516|-0.002466|0.429748|
|B-Long-456|0.291131|0.189613|0.435446|50.83|731|707|0|0.014052|0.064112|-0.002466|0.429748|
|A-Short-mean|0.302402|0.204228|0.451915|51.41|739.33|698.67|0|0.001122|0.135223|-0.002466|0.429748|
|A-Short-sd|0.001650|0.000945|0.001045|0.57|8.18|8.18|0|0.011829|0.000469|0.000000|0.000000|
|A-Long-mean|0.286860|0.185006|0.430123|50.86|731.33|706.67|0|0.003051|0.039325|-0.002466|0.429748|
|A-Long-sd|0.000193|0.000164|0.000191|0.21|3.09|3.09|0|0.005508|0.007716|0.000000|0.000000|
|B-Short-mean|0.366662|0.273068|0.522339|51.41|739.33|698.67|0|0.015175|0.291407|-0.002466|0.429748|
|B-Short-sd|0.010013|0.015916|0.015162|0.96|13.82|13.82|0|0.011730|0.018306|0.000000|0.000000|
|B-Long-mean|0.291117|0.188431|0.434085|50.12|720.67|717.33|0|0.005596|0.063395|-0.002466|0.429748|
|B-Long-sd|0.000181|0.000940|0.001082|0.78|11.26|11.26|0|0.008368|0.002087|0.000000|0.000000|

### 2024-10-01

|Run|MAE|MSE|RMSE|Sign %|Right|Wrong|Excluded|P mean|P SD|Y mean|Y SD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|zero|0.265928|0.155567|0.394420|—|0|0|1438|0.000000|0.000000|0.001867|0.394416|
|mean-Short|0.266039|0.155627|0.394496|50.10|719|716|3|0.009793|0.000000|0.001867|0.394416|
|median-Short|0.265934|0.155566|0.394419|50.10|719|716|3|0.003438|0.000000|0.001867|0.394416|
|A-Short-42|0.290019|0.186587|0.431957|48.85|701|734|3|0.016267|0.166113|0.001867|0.394416|
|A-Short-123|0.297797|0.192030|0.438212|47.80|686|749|3|-0.016302|0.172619|0.001867|0.394416|
|A-Short-456|0.292856|0.178539|0.422539|48.57|697|738|3|0.010763|0.152995|0.001867|0.394416|
|B-Short-42|0.355137|0.280264|0.529400|47.94|688|747|3|-0.004210|0.347399|0.001867|0.394416|
|B-Short-123|0.356783|0.318074|0.563981|48.99|703|732|3|-0.034586|0.379063|0.001867|0.394416|
|B-Short-456|0.337614|0.227520|0.476990|51.43|738|697|3|0.030947|0.275589|0.001867|0.394416|
|mean-Long|0.265932|0.155565|0.394417|50.10|719|716|3|0.002870|0.000000|0.001867|0.394416|
|median-Long|0.265932|0.155565|0.394418|50.10|719|716|3|0.003066|0.000000|0.001867|0.394416|
|A-Long-42|0.266819|0.157032|0.396272|50.31|722|713|3|0.006458|0.047458|0.001867|0.394416|
|A-Long-123|0.268085|0.156510|0.395613|50.87|730|705|3|0.010587|0.064244|0.001867|0.394416|
|A-Long-456|0.268204|0.159458|0.399322|50.17|720|715|3|0.002334|0.075310|0.001867|0.394416|
|B-Long-42|0.272455|0.159449|0.399311|48.85|701|734|3|0.006428|0.065499|0.001867|0.394416|
|B-Long-123|0.272634|0.158762|0.398450|49.83|715|720|3|0.021463|0.078765|0.001867|0.394416|
|B-Long-456|0.270042|0.159190|0.398987|51.78|743|692|3|-0.007794|0.073756|0.001867|0.394416|
|A-Short-mean|0.293557|0.185719|0.430903|48.41|694.67|740.33|3|0.003576|0.163909|0.001867|0.394416|
|A-Short-sd|0.003214|0.005542|0.006442|0.44|6.34|6.34|0|0.014234|0.008162|0.000000|0.000000|
|A-Long-mean|0.267703|0.157667|0.397069|50.45|724|711|3|0.006460|0.062338|0.001867|0.394416|
|A-Long-sd|0.000626|0.001284|0.001615|0.30|4.32|4.32|0|0.003370|0.011450|0.000000|0.000000|
|B-Short-mean|0.349845|0.275286|0.523457|49.45|709.67|725.33|3|-0.002616|0.334017|0.001867|0.394416|
|B-Short-sd|0.008675|0.037136|0.035761|1.46|20.95|20.95|0|0.026778|0.043290|0.000000|0.000000|
|B-Long-mean|0.271710|0.159134|0.398916|50.15|719.67|715.33|3|0.006699|0.072673|0.001867|0.394416|
|B-Long-sd|0.001182|0.000283|0.000355|1.22|17.46|17.46|0|0.011945|0.005470|0.000000|0.000000|

### 2025-01-01

|Run|MAE|MSE|RMSE|Sign %|Right|Wrong|Excluded|P mean|P SD|Y mean|Y SD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|zero|0.355272|0.270917|0.520496|—|0|0|1438|0.000000|0.000000|-0.001108|0.520495|
|mean-Short|0.355561|0.271048|0.520623|49.30|709|729|0|-0.012620|0.000000|-0.001108|0.520495|
|median-Short|0.355277|0.271019|0.520595|50.70|729|709|0|0.009071|0.000000|-0.001108|0.520495|
|A-Short-42|0.387325|0.315881|0.562033|48.89|703|735|0|-0.045443|0.199069|-0.001108|0.520495|
|A-Short-123|0.376864|0.308327|0.555272|51.32|738|700|0|-0.031745|0.201938|-0.001108|0.520495|
|A-Short-456|0.389090|0.323608|0.568866|48.05|691|747|0|-0.026419|0.211902|-0.001108|0.520495|
|B-Short-42|0.475660|0.443854|0.666223|51.25|737|701|0|-0.159439|0.375054|-0.001108|0.520495|
|B-Short-123|0.510322|0.546709|0.739397|49.58|713|725|0|-0.222222|0.456387|-0.001108|0.520495|
|B-Short-456|0.472759|0.455019|0.674551|50.56|727|711|0|-0.071911|0.400211|-0.001108|0.520495|
|mean-Long|0.355234|0.270940|0.520519|50.70|729|709|0|0.003834|0.000000|-0.001108|0.520495|
|median-Long|0.355234|0.270944|0.520523|50.70|729|709|0|0.004262|0.000000|-0.001108|0.520495|
|A-Long-42|0.355700|0.270887|0.520468|51.81|745|693|0|0.008717|0.054775|-0.001108|0.520495|
|A-Long-123|0.356288|0.274750|0.524166|52.92|761|677|0|0.004819|0.056140|-0.001108|0.520495|
|A-Long-456|0.355201|0.272730|0.522236|51.18|736|702|0|0.013606|0.045881|-0.001108|0.520495|
|B-Long-42|0.355958|0.273302|0.522783|50.49|726|712|0|0.012660|0.081622|-0.001108|0.520495|
|B-Long-123|0.359304|0.279729|0.528894|51.95|747|691|0|0.005755|0.088691|-0.001108|0.520495|
|B-Long-456|0.357473|0.277050|0.526355|52.02|748|690|0|-0.000905|0.092671|-0.001108|0.520495|
|A-Short-mean|0.384426|0.315939|0.562057|49.42|710.67|727.33|0|-0.034536|0.204303|-0.001108|0.520495|
|A-Short-sd|0.005395|0.006239|0.005550|1.39|19.94|19.94|0|0.008013|0.005500|0.000000|0.000000|
|A-Long-mean|0.355730|0.272789|0.522290|51.97|747.33|690.67|0|0.009047|0.052265|-0.001108|0.520495|
|A-Long-sd|0.000444|0.001578|0.001510|0.72|10.34|10.34|0|0.003595|0.004549|0.000000|0.000000|
|B-Short-mean|0.486247|0.481860|0.693391|50.46|725.67|712.33|0|-0.151191|0.410551|-0.001108|0.520495|
|B-Short-sd|0.017065|0.046081|0.032709|0.68|9.84|9.84|0|0.061641|0.034000|0.000000|0.000000|
|B-Long-mean|0.357578|0.276694|0.526011|51.48|740.33|697.67|0|0.005837|0.087662|-0.001108|0.520495|
|B-Long-sd|0.001368|0.002636|0.002507|0.71|10.14|10.14|0|0.005538|0.004569|0.000000|0.000000|

### 2025-04-01

|Run|MAE|MSE|RMSE|Sign %|Right|Wrong|Excluded|P mean|P SD|Y mean|Y SD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|zero|0.406134|0.402218|0.634207|—|0|0|1438|0.000000|0.000000|0.000537|0.634206|
|mean-Short|0.406273|0.402241|0.634225|48.57|698|739|1|-0.004320|0.000000|0.000537|0.634206|
|median-Short|0.406005|0.402244|0.634227|51.43|739|698|1|0.005702|0.000000|0.000537|0.634206|
|A-Short-42|0.422414|0.422976|0.650366|51.29|737|700|1|0.006138|0.191832|0.000537|0.634206|
|A-Short-123|0.426754|0.424645|0.651648|51.15|735|702|1|0.006339|0.189530|0.000537|0.634206|
|A-Short-456|0.427251|0.427231|0.653629|49.83|716|721|1|-0.022427|0.192283|0.000537|0.634206|
|B-Short-42|0.474358|0.498859|0.706300|49.97|718|719|1|-0.004686|0.304629|0.000537|0.634206|
|B-Short-123|0.488792|0.522585|0.722901|49.34|709|728|1|-0.042585|0.334480|0.000537|0.634206|
|B-Short-456|0.475539|0.488165|0.698688|49.97|718|719|1|-0.051881|0.308649|0.000537|0.634206|
|mean-Long|0.406105|0.402218|0.634206|51.43|739|698|1|0.001040|0.000000|0.000537|0.634206|
|median-Long|0.406042|0.402227|0.634214|51.43|739|698|1|0.003670|0.000000|0.000537|0.634206|
|A-Long-42|0.405322|0.399235|0.631850|51.08|734|703|1|-0.002902|0.042429|0.000537|0.634206|
|A-Long-123|0.410634|0.411284|0.641315|52.19|750|687|1|-0.007824|0.077249|0.000537|0.634206|
|A-Long-456|0.406128|0.402185|0.634180|50.03|719|718|1|-0.004474|0.051170|0.000537|0.634206|
|B-Long-42|0.410915|0.412169|0.642004|49.69|714|723|1|0.005032|0.069303|0.000537|0.634206|
|B-Long-123|0.408749|0.407649|0.638474|50.31|723|714|1|-0.024267|0.075942|0.000537|0.634206|
|B-Long-456|0.412057|0.414601|0.643895|49.20|707|730|1|-0.021533|0.096881|0.000537|0.634206|
|A-Short-mean|0.425473|0.424950|0.651881|50.75|729.33|707.67|1|-0.003316|0.191215|0.000537|0.634206|
|A-Short-sd|0.002173|0.001751|0.001342|0.66|9.46|9.46|0|0.013513|0.001205|0.000000|0.000000|
|A-Long-mean|0.407361|0.404235|0.635782|51.10|734.33|702.67|1|-0.005067|0.056949|0.000537|0.634206|
|A-Long-sd|0.002337|0.005128|0.004026|0.88|12.66|12.66|0|0.002053|0.014791|0.000000|0.000000|
|B-Short-mean|0.479563|0.503203|0.709296|49.76|715|722|1|-0.033051|0.315919|0.000537|0.634206|
|B-Short-sd|0.006544|0.014384|0.010109|0.30|4.24|4.24|0|0.020413|0.013227|0.000000|0.000000|
|B-Long-mean|0.410574|0.411473|0.641458|49.73|714.67|722.33|1|-0.013589|0.080709|0.000537|0.634206|
|B-Long-sd|0.001372|0.002881|0.002247|0.46|6.55|6.55|0|0.013214|0.011752|0.000000|0.000000|

## Training MSE progression

Each row reports the sample-weighted pre-update loss in pp² at four
epochs. Seconds include optimizer setup. Workers ran concurrently.

|UTC start|Run|Updates|1|10|20|30|Seconds|
|---|---|---:|---:|---:|---:|---:|---:|
|2024-07-01|A-Short-42|2700|0.146865|0.125562|0.120816|0.117282|0.401|
|2024-07-01|A-Short-123|2700|0.139147|0.123639|0.118724|0.115365|0.386|
|2024-07-01|A-Short-456|2700|0.136660|0.125596|0.119677|0.116118|0.384|
|2024-07-01|B-Short-42|2700|0.156478|0.110128|0.088176|0.075385|0.374|
|2024-07-01|B-Short-123|2700|0.163054|0.108291|0.089261|0.076957|0.378|
|2024-07-01|B-Short-456|2700|0.149796|0.107678|0.087095|0.075698|0.405|
|2024-07-01|A-Long-42|98550|0.207905|0.205889|0.205166|0.204421|14.639|
|2024-07-01|A-Long-123|98550|0.207783|0.205905|0.205200|0.204503|14.756|
|2024-07-01|A-Long-456|98550|0.207184|0.205772|0.205027|0.204388|14.837|
|2024-07-01|B-Long-42|98550|0.208968|0.204632|0.202074|0.199819|14.635|
|2024-07-01|B-Long-123|98550|0.209963|0.204703|0.202000|0.199524|14.435|
|2024-07-01|B-Long-456|98550|0.208400|0.204406|0.201480|0.198779|14.501|
|2024-10-01|A-Short-42|2700|0.139722|0.117911|0.112105|0.108235|0.376|
|2024-10-01|A-Short-123|2700|0.130923|0.117124|0.111619|0.108658|0.378|
|2024-10-01|A-Short-456|2700|0.128823|0.116933|0.109706|0.106458|0.376|
|2024-10-01|B-Short-42|2700|0.144586|0.098483|0.077708|0.064118|0.367|
|2024-10-01|B-Short-123|2700|0.157096|0.100191|0.081734|0.069799|0.368|
|2024-10-01|B-Short-456|2700|0.142110|0.098743|0.079019|0.066689|0.375|
|2024-10-01|A-Long-42|98550|0.184592|0.182501|0.181702|0.180975|14.430|
|2024-10-01|A-Long-123|98550|0.184931|0.182565|0.181681|0.181182|14.523|
|2024-10-01|A-Long-456|98550|0.184159|0.182708|0.181731|0.181118|14.554|
|2024-10-01|B-Long-42|98550|0.185305|0.181395|0.178503|0.175933|14.158|
|2024-10-01|B-Long-123|98550|0.188680|0.181462|0.178619|0.176379|14.115|
|2024-10-01|B-Long-456|98550|0.185390|0.181384|0.178953|0.176491|14.126|
|2025-01-01|A-Short-42|2700|0.298964|0.275268|0.260399|0.250838|0.378|
|2025-01-01|A-Short-123|2700|0.293496|0.269572|0.258203|0.249347|0.372|
|2025-01-01|A-Short-456|2700|0.291492|0.271529|0.255598|0.246430|0.372|
|2025-01-01|B-Short-42|2700|0.309547|0.235631|0.189399|0.163662|0.367|
|2025-01-01|B-Short-123|2700|0.318134|0.227540|0.181864|0.155738|0.366|
|2025-01-01|B-Short-456|2700|0.305732|0.227672|0.178801|0.150268|0.367|
|2025-01-01|A-Long-42|98550|0.181493|0.179977|0.178971|0.178351|14.819|
|2025-01-01|A-Long-123|98550|0.181705|0.179774|0.178651|0.177890|14.858|
|2025-01-01|A-Long-456|98550|0.181042|0.179588|0.178980|0.178359|14.846|
|2025-01-01|B-Long-42|98550|0.182281|0.179467|0.177506|0.175529|14.472|
|2025-01-01|B-Long-123|98550|0.184721|0.179797|0.177440|0.175302|14.303|
|2025-01-01|B-Long-456|98550|0.182274|0.179361|0.177040|0.174880|14.365|
|2025-04-01|A-Short-42|2700|0.185432|0.161877|0.153315|0.147462|0.379|
|2025-04-01|A-Short-123|2700|0.176381|0.160192|0.153105|0.147958|0.379|
|2025-04-01|A-Short-456|2700|0.173273|0.160009|0.150966|0.145133|0.377|
|2025-04-01|B-Short-42|2700|0.190204|0.131961|0.103046|0.086909|0.368|
|2025-04-01|B-Short-123|2700|0.201509|0.129553|0.102628|0.088832|0.370|
|2025-04-01|B-Short-456|2700|0.187493|0.134100|0.105635|0.090404|0.378|
|2025-04-01|A-Long-42|98550|0.205757|0.203486|0.202676|0.201944|14.535|
|2025-04-01|A-Long-123|98550|0.205737|0.203624|0.202347|0.201757|14.603|
|2025-04-01|A-Long-456|98550|0.205148|0.203797|0.202764|0.202127|14.724|
|2025-04-01|B-Long-42|98550|0.206570|0.202785|0.199897|0.196752|14.411|
|2025-04-01|B-Long-123|98550|0.208160|0.202882|0.200266|0.197393|14.258|
|2025-04-01|B-Long-456|98550|0.206304|0.203028|0.200094|0.197067|14.255|

## Pooled relative MAE changes

Positive values mean higher error in percent. Mean rows compare seed
mean errors. Mean and median references use the corresponding history.
Short references use the same markets and A references the same history.

|Run|vs zero|vs mean|vs median|vs short|vs A|Wins vs zero / 4|
|---|---:|---:|---:|---:|---:|---:|
|A-Short-42|+6.5587|+6.5053|+6.5613|—|—|0|
|A-Short-123|+6.9924|+6.9388|+6.9949|—|—|0|
|A-Short-456|+7.4258|+7.3720|+7.4283|—|—|0|
|A-Short-mean|+6.9923|+6.9387|+6.9948|—|—|0|
|A-Long-42|+0.0703|+0.0777|+0.0822|-6.0890|—|1|
|A-Long-123|+0.5804|+0.5878|+0.5923|-5.9929|—|1|
|A-Long-456|+0.1877|+0.1950|+0.1996|-6.7378|—|2|
|A-Long-mean|+0.2795|+0.2868|+0.2914|-6.2741|—|0|
|B-Short-42|+26.8430|+26.7795|+26.8460|—|+19.0358|0|
|B-Short-123|+30.4196|+30.3542|+30.4226|—|+21.8961|0|
|B-Short-456|+26.8335|+26.7699|+26.8365|—|+18.0661|0|
|B-Short-mean|+28.0320|+27.9679|+28.0350|—|+19.6647|0|
|B-Long-42|+1.2693|+1.2767|+1.2813|-20.1617|+1.1981|0|
|B-Long-123|+1.3389|+1.3463|+1.3509|-22.2978|+0.7541|0|
|B-Long-456|+1.2726|+1.2800|+1.2846|-20.1531|+1.0829|0|
|B-Long-mean|+1.2936|+1.3010|+1.3056|-20.8841|+1.0113|0|

# HH-06 selective forecasts

## Fixed before conditional scoring

Use the successful HH-05 predictions only. A-Long had the lowest neural
development MAE and is primary. B-Long is secondary. For each HH-05 date,
model and seed (42, 123, 456), sort by close, skip 336 and select only
magnitudes strictly above the NumPy linear 90th percentile of the preceding
336 magnitudes. Reset each period. No quota, outcomes or future inputs.
Compare mean sign(forecast) × ETH return on selected versus all eligible
closes in pp. Pool observations across dates within seed, then equally
average seed differences. Report selected, skipped and eligible counts,
shares, forecast signs, direction counts and accuracy (exclude either zero
only here), signed moves, same-time always-up and always-down moves, MAE
and zero MAE (mean absolute move). Undefined metrics are null. Check date
and seed consistency. These are shared development observations.

## Findings

A-Long averaged +0.011003 selected versus +0.002592 eligible (+0.008411 pp).
This exceeded both selected controls (+0.004734 up and −0.004734 down),
but only seed 42 beat both or improved over eligible. January dominated
(+0.059299), with all seeds improving and beating both controls. July
improved (+0.017040), though no individual seed beat both controls there.
October (−0.020062) and April (−0.029802) reversed. Accuracy fell from
50.92% to 50.56% even as mean absolute moves rose from 0.328151 to
0.432458 pp. The result gives little support for consistent direction skill.

B-Long averaged +0.035183 versus +0.000952 (+0.034232 pp). All pooled seeds
and all four date averages improved, most strongly for seed 42 and January.
Accuracy rose from 50.69% to 52.46%. Always-up did better (+0.043476 pp)
on the same selected timestamps for every pooled seed and every date mean.
Always-down averaged −0.043476. Both networks selected larger moves and
lost to zero on selected MAE. Magnitude alone cannot establish direction
skill. These exploratory close-to-close measures precede costs, assume
no executable fills and represent no realized P&L. No calibration,
significance, independent validation or profitability inference.

## Checks

Run `.venv/bin/python selective.py` twice. Two fresh ignored directories
had byte-identical config, selected close times and results. All 11 input
SHA256 values matched before and after each invocation. Checked the pinned
manifest, four verified monthly ETH partitions, reviewed HH-05 configuration
by exact hash, four prediction files and results. Recomputed all HH-05 score
sections exactly. Each period had 1,438 distinct finite rows on the exact
half-hour grid with targets 1,800,000 ms later. All 5,752 returns matched
ETH closes exactly. Each seed had 1,102 eligible per date and 4,408 pooled.
No market downloads or experiment training. The offline suite includes
existing synthetic training tests. All 58 tests passed.

## HH-06 score detail

S, K and E mean selected, skipped after warm-up and eligible. Shares and
accuracy are percentages. U/D/Z are forecast signs, C/I/X are correct,
incorrect and excluded. Zero MAE equals mean absolute actual move. Signed,
up, down and both MAEs are pp. Δ is S minus E signed move, shown on S rows.
Mean rows average seed metrics including counts, rounded for display.

### A-Long 2024-07-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|104|9.44|58/46/0|52/52/0|50.00|0.028934|0.031291|-0.031291|0.362619|0.358334|0.012782|
|42|K|998|90.56|603/395/0|518/480/0|51.90|0.014820|0.010405|-0.010405|0.269183|0.269444||
|42|E|1102|100.00|661/441/0|570/532/0|51.72|0.016152|0.012376|-0.012376|0.278001|0.277833||
|123|S|105|9.53|55/50/0|51/54/0|48.57|-0.008330|-0.018568|0.018568|0.348870|0.348658|0.001007|
|123|K|997|90.47|431/566/0|510/487/0|51.15|-0.009443|0.015635|-0.015635|0.270633|0.270374||
|123|E|1102|100.00|486/616/0|561/541/0|50.91|-0.009337|0.012376|-0.012376|0.278087|0.277833||
|456|S|108|9.80|70/38/0|57/51/0|52.78|0.048291|0.049120|-0.049120|0.336989|0.340616|0.037332|
|456|K|994|90.20|776/218/0|508/486/0|51.11|0.006903|0.008383|-0.008383|0.270936|0.271011||
|456|E|1102|100.00|846/256/0|565/537/0|51.27|0.010959|0.012376|-0.012376|0.277410|0.277833||
|mean|S|105.67|9.59|61.0/44.67/0.0|53.33/52.33/0.0|50.45|0.022965|0.020614|-0.020614|0.349493|0.349203|0.017040|
|mean|K|996.33|90.41|603.33/393.0/0.0|512.0/484.33/0.0|51.39|0.004093|0.011474|-0.011474|0.270251|0.270276||
|mean|E|1102.0|100.00|664.33/437.67/0.0|565.33/536.67/0.0|51.30|0.005925|0.012376|-0.012376|0.277832|0.277833||

### A-Long 2024-10-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|113|10.25|78/35/0|60/52/1|53.57|-0.017604|0.048184|-0.048184|0.276425|0.270588|0.000910|
|42|K|989|89.75|348/641/0|486/501/2|49.24|-0.018617|0.004205|-0.004205|0.257419|0.256880||
|42|E|1102|100.00|426/676/0|546/553/3|49.68|-0.018513|0.008715|-0.008715|0.259368|0.258286||
|123|S|129|11.71|83/46/0|59/68/2|46.46|0.007066|-0.050127|0.050127|0.300957|0.277294|-0.008173|
|123|K|973|88.29|729/244/0|507/465/1|52.16|0.016323|0.016516|-0.016516|0.255246|0.255766||
|123|E|1102|100.00|812/290/0|566/533/3|51.50|0.015239|0.008715|-0.008715|0.260597|0.258286||
|456|S|109|9.89|55/54/0|57/51/1|52.78|-0.071295|0.024832|-0.024832|0.347487|0.322151|-0.052921|
|456|K|993|90.11|544/449/0|488/503/2|49.24|-0.012565|0.006946|-0.006946|0.252023|0.251276||
|456|E|1102|100.00|599/503/0|545/554/3|49.59|-0.018374|0.008715|-0.008715|0.261465|0.258286||
|mean|S|117.0|10.62|72.0/45.0/0.0|58.67/57.0/1.33|50.94|-0.027278|0.007630|-0.007630|0.308290|0.290011|-0.020062|
|mean|K|985.0|89.38|540.33/444.67/0.0|493.67/489.67/1.67|50.21|-0.004953|0.009222|-0.009222|0.254896|0.254641||
|mean|E|1102.0|100.00|612.33/489.67/0.0|552.33/546.67/3.0|50.26|-0.007216|0.008715|-0.008715|0.260477|0.258286||

### A-Long 2025-01-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|118|10.71|75/43/0|59/59/0|50.00|0.124575|0.030087|-0.030087|0.550496|0.545965|0.112682|
|42|K|984|89.29|766/218/0|512/472/0|52.03|-0.001620|-0.006843|0.006843|0.372069|0.372497||
|42|E|1102|100.00|841/261/0|571/531/0|51.81|0.011892|-0.002888|0.002888|0.391175|0.391072||
|123|S|122|11.07|60/62/0|64/58/0|52.46|0.016611|-0.000129|0.000129|0.599809|0.578223|0.022167|
|123|K|980|88.93|698/282/0|504/476/0|51.43|-0.008315|-0.003232|0.003232|0.367314|0.367774||
|123|E|1102|100.00|758/344/0|568/534/0|51.54|-0.005556|-0.002888|0.002888|0.393053|0.391072||
|456|S|115|10.44|78/37/0|65/50/0|56.52|0.047919|-0.005642|0.005642|0.565407|0.561344|0.043047|
|456|K|987|89.56|822/165/0|497/490/0|50.35|-0.000143|-0.002567|0.002567|0.371154|0.371233||
|456|E|1102|100.00|900/202/0|562/540/0|51.00|0.004872|-0.002888|0.002888|0.391425|0.391072||
|mean|S|118.33|10.74|71.0/47.33/0.0|62.67/55.67/0.0|52.99|0.063035|0.008106|-0.008106|0.571904|0.561844|0.059299|
|mean|K|983.67|89.26|762.0/221.67/0.0|504.33/479.33/0.0|51.27|-0.003360|-0.004214|0.004214|0.370179|0.370501||
|mean|E|1102.0|100.00|833.0/269.0/0.0|567.0/535.0/0.0|51.45|0.003736|-0.002888|0.002888|0.391884|0.391072||

### A-Long 2025-04-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|111|10.07|65/46/0|58/53/0|52.25|0.077503|-0.087441|0.087441|0.423003|0.421683|0.057724|
|42|K|991|89.93|322/669/0|496/494/1|50.10|0.013313|0.026859|-0.026859|0.381276|0.381351||
|42|E|1102|100.00|387/715/0|554/547/1|50.32|0.019779|0.015346|-0.015346|0.385479|0.385413||
|123|S|105|9.53|23/82/0|48/57/0|45.71|-0.102298|0.025125|-0.025125|0.595120|0.560872|-0.102852|
|123|K|997|90.47|767/230/0|538/458/1|54.02|0.011386|0.014316|-0.014316|0.366901|0.366935||
|123|E|1102|100.00|790/312/0|586/515/1|53.22|0.000554|0.015346|-0.015346|0.388646|0.385413||
|456|S|101|9.17|29/72/0|45/56/0|44.55|-0.040844|0.017411|-0.017411|0.625550|0.612827|-0.044278|
|456|K|1001|90.83|170/831/0|489/511/1|48.90|0.007901|0.015138|-0.015138|0.362348|0.362468||
|456|E|1102|100.00|199/903/0|534/567/1|48.50|0.003434|0.015346|-0.015346|0.386471|0.385413||
|mean|S|105.67|9.59|39.0/66.67/0.0|50.33/55.33/0.0|47.51|-0.021880|-0.014968|0.014968|0.547891|0.531794|-0.029802|
|mean|K|996.33|90.41|419.67/576.67/0.0|507.67/487.67/1.0|51.01|0.010867|0.018771|-0.018771|0.370175|0.370251||
|mean|E|1102.0|100.00|458.67/643.33/0.0|558.0/543.0/1.0|50.68|0.007922|0.015346|-0.015346|0.386866|0.385413||

### A-Long pooled

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|446|10.12|276/170/0|229/216/1|51.46|0.054535|0.005703|-0.005703|0.405516|0.401511|0.047207|
|42|K|3962|89.88|2039/1923/0|2012/1947/3|50.82|0.002013|0.008689|-0.008689|0.319837|0.319893||
|42|E|4408|100.00|2315/2093/0|2241/2163/4|50.89|0.007328|0.008387|-0.008387|0.328506|0.328151||
|123|S|461|10.46|221/240/0|222/237/2|48.37|-0.018824|-0.012567|0.012567|0.457959|0.437776|-0.019049|
|123|K|3947|89.54|2625/1322/0|2059/1886/2|52.19|0.002450|0.010835|-0.010835|0.315162|0.315347||
|123|E|4408|100.00|2846/1562/0|2281/2123/4|51.79|0.000225|0.008387|-0.008387|0.330096|0.328151||
|456|S|433|9.82|232/201/0|224/208/1|51.85|-0.002703|0.021065|-0.021065|0.467606|0.458086|-0.002926|
|456|K|3975|90.18|2312/1663/0|1982/1990/3|49.90|0.000541|0.007006|-0.007006|0.314115|0.313997||
|456|E|4408|100.00|2544/1864/0|2206/2198/4|50.09|0.000223|0.008387|-0.008387|0.329193|0.328151||
|mean|S|446.67|10.13|243.0/203.67/0.0|225.0/220.33/1.33|50.56|0.011003|0.004734|-0.004734|0.443694|0.432458|0.008411|
|mean|K|3961.33|89.87|2325.33/1636.0/0.0|2017.67/1941.0/2.67|50.97|0.001668|0.008843|-0.008843|0.316371|0.316412||
|mean|E|4408.0|100.00|2568.33/1839.67/0.0|2242.67/2161.33/4.0|50.92|0.002592|0.008387|-0.008387|0.329265|0.328151||

### B-Long 2024-07-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|115|10.44|72/43/0|64/51/0|55.65|0.054332|0.074757|-0.074757|0.360765|0.349389|0.064950|
|42|K|987|89.56|412/575/0|475/512/0|48.13|-0.018185|0.005107|-0.005107|0.272638|0.269496||
|42|E|1102|100.00|484/618/0|539/563/0|48.91|-0.010617|0.012376|-0.012376|0.281835|0.277833||
|123|S|103|9.35|44/59/0|50/53/0|48.54|0.024314|0.076156|-0.076156|0.334688|0.306711|0.018608|
|123|K|999|90.65|494/505/0|517/482/0|51.75|0.003787|0.005800|-0.005800|0.275200|0.274856||
|123|E|1102|100.00|538/564/0|567/535/0|51.45|0.005706|0.012376|-0.012376|0.280760|0.277833||
|456|S|108|9.80|82/26/0|57/51/0|52.78|0.042952|0.025595|-0.025595|0.304883|0.286196|0.054496|
|456|K|994|90.20|652/342/0|498/496/0|50.10|-0.017465|0.010939|-0.010939|0.279680|0.276924||
|456|E|1102|100.00|734/368/0|555/547/0|50.36|-0.011544|0.012376|-0.012376|0.282150|0.277833||
|mean|S|108.67|9.86|66.0/42.67/0.0|57.0/51.67/0.0|52.32|0.040533|0.058836|-0.058836|0.333445|0.314099|0.046018|
|mean|K|993.33|90.14|519.33/474.0/0.0|496.67/496.67/0.0|49.99|-0.010621|0.007282|-0.007282|0.275839|0.273758||
|mean|E|1102.0|100.00|585.33/516.67/0.0|553.67/548.33/0.0|50.24|-0.005485|0.012376|-0.012376|0.281582|0.277833||

### B-Long 2024-10-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|122|11.07|75/47/0|59/62/1|48.76|0.023959|0.008688|-0.008688|0.347602|0.307766|0.030882|
|42|K|980|88.93|391/589/0|469/509/2|47.96|-0.010768|0.008718|-0.008718|0.255094|0.252126||
|42|E|1102|100.00|466/636/0|528/571/3|48.04|-0.006924|0.008715|-0.008715|0.265335|0.258286||
|123|S|129|11.71|108/21/0|65/62/2|51.18|0.017649|0.013451|-0.013451|0.304423|0.265690|0.012251|
|123|K|973|88.29|636/337/0|494/478/1|50.82|0.003774|0.008087|-0.008087|0.259783|0.257304||
|123|E|1102|100.00|744/358/0|559/540/3|50.86|0.005398|0.008715|-0.008715|0.265009|0.258286||
|456|S|132|11.98|50/82/0|63/68/1|48.09|-0.005991|0.017518|-0.017518|0.308993|0.264929|-0.014723|
|456|K|970|88.02|525/445/0|515/453/2|53.20|0.010735|0.007517|-0.007517|0.257496|0.257382||
|456|E|1102|100.00|575/527/0|578/521/3|52.59|0.008732|0.008715|-0.008715|0.263664|0.258286||
|mean|S|127.67|11.58|77.67/50.0/0.0|62.33/64.0/1.33|49.34|0.011872|0.013219|-0.013219|0.320339|0.279462|0.009470|
|mean|K|974.33|88.42|517.33/457.0/0.0|492.67/480.0/1.67|50.66|0.001247|0.008107|-0.008107|0.257458|0.255604||
|mean|E|1102.0|100.00|595.0/507.0/0.0|555.0/544.0/3.0|50.50|0.002402|0.008715|-0.008715|0.264670|0.258286||

### B-Long 2025-01-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|121|10.98|86/35/0|74/47/0|61.16|0.170368|0.146278|-0.146278|0.465636|0.482318|0.166646|
|42|K|981|89.02|609/372/0|501/480/0|51.07|-0.016833|-0.021287|0.021287|0.378534|0.379817||
|42|E|1102|100.00|695/407/0|575/527/0|52.18|0.003722|-0.002888|0.002888|0.388098|0.391072||
|123|S|117|10.62|63/54/0|59/58/0|50.43|-0.046480|0.080966|-0.080966|0.504172|0.482645|-0.049746|
|123|K|985|89.38|650/335/0|502/483/0|50.96|0.009175|-0.012849|0.012849|0.381435|0.380195||
|123|E|1102|100.00|713/389/0|561/541/0|50.91|0.003266|-0.002888|0.002888|0.394466|0.391072||
|456|S|125|11.34|49/76/0|65/60/0|52.00|0.059139|0.006038|-0.006038|0.551149|0.539512|0.050843|
|456|K|977|88.66|620/357/0|514/463/0|52.61|0.001790|-0.004030|0.004030|0.371481|0.372080||
|456|E|1102|100.00|669/433/0|579/523/0|52.54|0.008295|-0.002888|0.002888|0.391860|0.391072||
|mean|S|121.0|10.98|66.0/55.0/0.0|66.0/55.0/0.0|54.53|0.061009|0.077760|-0.077760|0.506986|0.501492|0.055915|
|mean|K|981.0|89.02|626.33/354.67/0.0|505.67/475.33/0.0|51.55|-0.001956|-0.012722|0.012722|0.377150|0.377364||
|mean|E|1102.0|100.00|692.33/409.67/0.0|571.67/530.33/0.0|51.88|0.005094|-0.002888|0.002888|0.391475|0.391072||

### B-Long 2025-04-01

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|104|9.44|58/46/0|55/49/0|52.88|0.010212|0.110503|-0.110503|0.546972|0.528954|-0.005091|
|42|K|998|90.56|335/663/0|506/491/1|50.75|0.015834|0.005430|-0.005430|0.372272|0.370455||
|42|E|1102|100.00|393/709/0|561/540/1|50.95|0.015303|0.015346|-0.015346|0.388759|0.385413||
|123|S|108|9.80|16/92/0|61/47/0|56.48|0.075224|-0.090356|0.090356|0.524383|0.519510|0.081414|
|123|K|994|90.20|557/437/0|490/503/1|49.35|-0.015036|0.026831|-0.026831|0.373101|0.370844||
|123|E|1102|100.00|573/529/0|551/550/1|50.05|-0.006190|0.015346|-0.015346|0.387927|0.385413||
|456|S|106|9.62|19/87/0|55/51/0|51.89|-0.006328|0.060534|-0.060534|0.481010|0.456834|-0.002600|
|456|K|996|90.38|341/655/0|489/506/1|49.15|-0.003451|0.010537|-0.010537|0.380394|0.377813||
|456|E|1102|100.00|360/742/0|544/557/1|49.41|-0.003728|0.015346|-0.015346|0.390072|0.385413||
|mean|S|106.0|9.62|31.0/75.0/0.0|57.0/49.0/0.0|53.75|0.026369|0.026894|-0.026894|0.517455|0.501766|0.024574|
|mean|K|996.0|90.38|411.0/585.0/0.0|495.0/500.0/1.0|49.75|-0.000884|0.014266|-0.014266|0.375255|0.373037||
|mean|E|1102.0|100.00|442.0/660.0/0.0|552.0/549.0/1.0|50.14|0.001795|0.015346|-0.015346|0.388919|0.385413||

### B-Long pooled

|Seed|Set|N|Share|U/D/Z|C/I/X|Acc|Signed|Up|Down|MAE|Zero MAE|Δ|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|42|S|462|10.48|291/171/0|252/209/1|54.66|0.066770|0.084089|-0.084089|0.426672|0.413634|0.066399|
|42|K|3946|89.52|1747/2199/0|1951/1992/3|49.48|-0.007403|-0.000476|0.000476|0.319806|0.318143||
|42|E|4408|100.00|2038/2370/0|2203/2201/4|50.02|0.000371|0.008387|-0.008387|0.331007|0.328151||
|123|S|457|10.37|231/226/0|235/220/2|51.65|0.016340|0.020337|-0.020337|0.414365|0.390463|0.014295|
|123|K|3951|89.63|2337/1614/0|2003/1946/2|50.72|0.000392|0.007005|-0.007005|0.322518|0.320944||
|123|E|4408|100.00|2568/1840/0|2238/2166/4|50.82|0.002045|0.008387|-0.008387|0.332041|0.328151||
|456|S|471|10.69|200/271/0|240/230/1|51.06|0.022441|0.026004|-0.026004|0.411030|0.385867|0.022002|
|456|K|3937|89.31|2138/1799/0|2016/1918/3|51.25|-0.002193|0.006280|-0.006280|0.322474|0.321246||
|456|E|4408|100.00|2338/2070/0|2256/2148/4|51.23|0.000439|0.008387|-0.008387|0.331937|0.328151||
|mean|S|463.33|10.51|240.67/222.67/0.0|242.33/219.67/1.33|52.46|0.035183|0.043476|-0.043476|0.417356|0.396655|0.034232|
|mean|K|3944.67|89.49|2074.0/1870.67/0.0|1990.0/1952.0/2.67|50.48|-0.003068|0.004269|-0.004269|0.321600|0.320111||
|mean|E|4408.0|100.00|2314.67/2093.33/0.0|2232.33/2171.67/4.0|50.69|0.000952|0.008387|-0.008387|0.331661|0.328151||

# HH-07 ETH probabilities

Started from verified HH-06 a2cef1bd2e65faedc1ffe38662cad3b16cb71967.
Run `.venv/bin/python probabilities.py` in the existing environment
(Python 3.14.4, NumPy 2.5.5, Polars 2.2.0, Torch 2.16.0+cpu).

## Benchmark and fixed protocol

Verified HH-05 config, predictions, scores, times and actuals against
pinned HH-04 ETH prices. Activity is mean absolute log(close/open) over
the 12 completed bars ending at each forecast. Reset each period, skip
336 forecasts, then require activity strictly above the linear 90th
percentile of the preceding 336. Before training, reproduced 99, 115,
152 and 77 selections. Mean absolute 30-minute return was 0.534070 pp
on 443 selected closes versus 0.328151 on 4,408 eligible. This exploratory
benchmark followed HH-06. All methods share the same mask.

Each UTC start below splits the preceding 730 days from the next 30 days.
Sample each partition independently at t = 11 through N−7 with strides
1 and 6 respectively (210,223 and 1,438 samples). Use 12 ETH bars oldest
first, HH-02 features in original order, population z scores over unique
training candles. For r = 100 × (close[t+6]/close[t] − 1), c is the linear
training 75th percentile of |r| in pp. Below −c is DOWN, above c UP,
otherwise MIDDLE. This threshold measures relative size, independent of costs.
Freeze training class frequencies and ten activity bins using linear training
deciles, ties to the right and (class count + 1)/(bin count + 3).

|Start|c (pp)|Training DOWN / MIDDLE / UP|
|---|---:|---|
|2024-07-01|0.331744|0.122327 / 0.749999 / 0.127674|
|2024-10-01|0.310014|0.122889 / 0.749999 / 0.127113|
|2025-01-01|0.324045|0.122908 / 0.749999 / 0.127094|
|2025-04-01|0.344991|0.124615 / 0.749999 / 0.125386|

Config saved before fitting. Fresh 48 → 16 ReLU → 3 logits, unweighted
cross-entropy, Adam 0.001, 30 epochs, shuffled batches of 64 including
the tail, separate same-seed shuffle generator. Deterministic single-thread
CPU per period, four workers. Softmax at evaluation. No tuning.

## Findings and checks

Direction MSE fell by 0.000627 versus activity alone, 0.000723 versus
frequency and 0.000725 versus zero. All 3 pooled seeds and 3 of 4 period
averages beat every control. Individual wins were 3/3 in July, 0/3 in
October, 2/3 in January and 2/3 in April. April contributed most versus
activity. The small gain spans several periods and seeds. Size beat both
controls in all 12 comparisons. On the secondary subset January contributed
most of the directional gain versus activity and July reversed. The same
development dates recur across seeds and training windows overlap.
These descriptive results cannot establish dependable direction skill,
statistical significance or profitability. June 26–30, 2025 stayed excluded
from modeling and July 2025 onward remains reserved.

The single run took 38.683 s including verification through final hashes.
Peak RSS was 350,212 KiB for the parent and 582,608, 582,148, 582,900 and
582,552 KiB for workers in date order. These are separate high-water marks.
All 705 prior data files matched before and after. All 12 reloads matched
exactly, including fresh-process checks with HH-02 features. Rechecked
labels, masks and saved scores. All 65 offline tests passed with
`.venv/bin/python -m unittest -vb`. No fit or benchmark failures.
Sandbox DNS and Git metadata restrictions required elevated Git commands.

## Score tables

Lower is better. Direction and size are MSE of P(UP) minus P(DOWN)
and their sum against D and |D| respectively, where D is −1, 0, +1.
Brier sums squared errors across all three classes before averaging.
F denotes training frequencies and A activity bins. Differences subtract
the indicated control from the network. Z predicts zero direction only.
Probability triples follow DOWN / MIDDLE / UP. Pool rows within each
seed then average metrics equally without combining predictions.

### All forecasts

|Start|N|Observed|Z direction|
|---|---:|---|---:|
|2024-07-01|1438|0.13839 / 0.71419 / 0.14743|0.2858136|
|2024-10-01|1438|0.14534 / 0.70862 / 0.14604|0.2913769|
|2025-01-01|1438|0.20376 / 0.59527 / 0.20097|0.4047288|
|2025-04-01|1438|0.19332 / 0.61683 / 0.18985|0.3831711|
|pooled|5752|0.17020 / 0.65873 / 0.17107|0.3412726|

|Start|Run|Direction|Size|Brier|Mean probabilities|Δ direction F / A / Z|Δ size F / A|
|---|---|---:|---:|---:|---|---|---|
|2024-07-01|F|0.2857455|0.2054067|0.4509829|0.12233 / 0.75000 / 0.12767|||
|2024-07-01|A|0.2854571|0.1859694|0.4216826|0.13707 / 0.72109 / 0.14184|||
|2024-07-01|42|0.2849647|0.1834604|0.4176729|0.12260 / 0.74773 / 0.12967|-0.0007808 / -0.0004923 / -0.0008489|-0.0219464 / -0.0025090|
|2024-07-01|123|0.2854033|0.1847841|0.4198779|0.12236 / 0.75409 / 0.12355|-0.0003422 / -0.0000537 / -0.0004103|-0.0206226 / -0.0011852|
|2024-07-01|456|0.2839441|0.1830871|0.4166026|0.12197 / 0.74211 / 0.13591|-0.0018015 / -0.0015130 / -0.0018696|-0.0223197 / -0.0028823|
|2024-07-01|mean|0.2847707|0.1837772|0.4180511|0.12231 / 0.74798 / 0.12971|-0.0009748 / -0.0006864 / -0.0010429|-0.0216295 / -0.0021922|
|2024-10-01|F|0.2913889|0.2081884|0.4579770|0.12289 / 0.75000 / 0.12711|||
|2024-10-01|A|0.2911253|0.1937617|0.4362053|0.12523 / 0.74587 / 0.12890|||
|2024-10-01|42|0.2912738|0.1901839|0.4309128|0.12023 / 0.75691 / 0.12285|-0.0001151 / +0.0001486 / -0.0001031|-0.0180044 / -0.0035778|
|2024-10-01|123|0.2915194|0.1898980|0.4306066|0.11772 / 0.75659 / 0.12569|+0.0001305 / +0.0003941 / +0.0001424|-0.0182904 / -0.0038638|
|2024-10-01|456|0.2911994|0.1922508|0.4339759|0.11684 / 0.76870 / 0.11446|-0.0001895 / +0.0000741 / -0.0001775|-0.0159376 / -0.0015110|
|2024-10-01|mean|0.2913309|0.1907776|0.4318318|0.11827 / 0.76073 / 0.12100|-0.0000580 / +0.0002056 / -0.0000461|-0.0174108 / -0.0029842|
|2025-01-01|F|0.4047696|0.2648640|0.5996808|0.12291 / 0.75000 / 0.12709|||
|2025-01-01|A|0.4045929|0.2168645|0.5275932|0.16080 / 0.67246 / 0.16673|||
|2025-01-01|42|0.4040732|0.2067457|0.5121552|0.16522 / 0.66203 / 0.17275|-0.0006964 / -0.0005197 / -0.0006556|-0.0581183 / -0.0101188|
|2025-01-01|123|0.4029036|0.2091184|0.5151294|0.15611 / 0.67185 / 0.17203|-0.0018660 / -0.0016893 / -0.0018251|-0.0557457 / -0.0077461|
|2025-01-01|456|0.4051638|0.2051824|0.5103555|0.16680 / 0.64810 / 0.18510|+0.0003942 / +0.0005709 / +0.0004351|-0.0596816 / -0.0116821|
|2025-01-01|mean|0.4040469|0.2070155|0.5125467|0.16271 / 0.66066 / 0.17663|-0.0007227 / -0.0005460 / -0.0006819|-0.0578485 / -0.0098490|
|2025-04-01|F|0.3831770|0.2540852|0.5727163|0.12462 / 0.75000 / 0.12539|||
|2025-04-01|A|0.3835250|0.2160389|0.5158209|0.16985 / 0.65758 / 0.17258|||
|2025-04-01|42|0.3832922|0.2073669|0.5026964|0.18404 / 0.63955 / 0.17641|+0.0001152 / -0.0002328 / +0.0001211|-0.0467183 / -0.0086721|
|2025-04-01|123|0.3814608|0.2085771|0.5035961|0.17704 / 0.64606 / 0.17691|-0.0017163 / -0.0020642 / -0.0017103|-0.0455081 / -0.0074618|
|2025-04-01|456|0.3813744|0.2082386|0.5030451|0.17630 / 0.65089 / 0.17281|-0.0018026 / -0.0021506 / -0.0017967|-0.0458466 / -0.0078003|
|2025-04-01|mean|0.3820425|0.2080609|0.5031125|0.17912 / 0.64550 / 0.17538|-0.0011346 / -0.0014825 / -0.0011286|-0.0460244 / -0.0079781|
|pooled|F|0.3412703|0.2331361|0.5203393|0.12318 / 0.75000 / 0.12682|||
|pooled|A|0.3411751|0.2031586|0.4753255|0.14824 / 0.69925 / 0.15251|||
|pooled|42|0.3409010|0.1969392|0.4658593|0.14802 / 0.70156 / 0.15042|-0.0003693 / -0.0002741 / -0.0003716|-0.0361969 / -0.0062194|
|pooled|123|0.3403218|0.1980944|0.4673025|0.14331 / 0.70715 / 0.14954|-0.0009485 / -0.0008533 / -0.0009508|-0.0350417 / -0.0050642|
|pooled|456|0.3404204|0.1971897|0.4659948|0.14548 / 0.70245 / 0.15207|-0.0008498 / -0.0007546 / -0.0008522|-0.0359464 / -0.0059689|
|pooled|mean|0.3405477|0.1974078|0.4663855|0.14560 / 0.70372 / 0.15068|-0.0007225 / -0.0006273 / -0.0007249|-0.0357283 / -0.0057509|

### Activity subset

|Start|N|Observed|Z direction|
|---|---:|---|---:|
|2024-07-01|99|0.22222 / 0.43434 / 0.34343|0.5656566|
|2024-10-01|115|0.20870 / 0.53043 / 0.26087|0.4695652|
|2025-01-01|152|0.36184 / 0.26974 / 0.36842|0.7302632|
|2025-04-01|77|0.29870 / 0.45455 / 0.24675|0.5454545|
|pooled|443|0.27991 / 0.40632 / 0.31377|0.5936795|

|Start|Run|Direction|Size|Brier|Mean probabilities|Δ direction F / A / Z|Δ size F / A|
|---|---|---:|---:|---:|---|---|---|
|2024-07-01|F|0.5643890|0.3453275|0.8001858|0.12233 / 0.75000 / 0.12767|||
|2024-07-01|A|0.5606296|0.2413455|0.6423331|0.25191 / 0.47502 / 0.27306|||
|2024-07-01|42|0.5659308|0.2408189|0.6441937|0.22290 / 0.53209 / 0.24501|+0.0015419 / +0.0053012 / +0.0002743|-0.1045087 / -0.0005267|
|2024-07-01|123|0.5752808|0.2432725|0.6525491|0.22963 / 0.53999 / 0.23038|+0.0108918 / +0.0146512 / +0.0096242|-0.1020551 / +0.0019269|
|2024-07-01|456|0.5552875|0.2391451|0.6363614|0.21877 / 0.53171 / 0.24952|-0.0091015 / -0.0053421 / -0.0103691|-0.1061824 / -0.0022004|
|2024-07-01|mean|0.5654997|0.2410788|0.6443681|0.22377 / 0.53459 / 0.24164|+0.0011107 / +0.0048701 / -0.0001569|-0.1042487 / -0.0002667|
|2024-10-01|F|0.4691423|0.2972821|0.6804943|0.12289 / 0.75000 / 0.12711|||
|2024-10-01|A|0.4690566|0.2462975|0.6039745|0.24330 / 0.50116 / 0.25554|||
|2024-10-01|42|0.4695039|0.2334277|0.5848934|0.22879 / 0.53401 / 0.23720|+0.0003616 / +0.0004473 / -0.0000613|-0.0638544 / -0.0128698|
|2024-10-01|123|0.4635885|0.2330991|0.5814430|0.21942 / 0.55008 / 0.23050|-0.0055538 / -0.0054681 / -0.0059767|-0.0641829 / -0.0131983|
|2024-10-01|456|0.4621613|0.2368527|0.5863597|0.22616 / 0.54758 / 0.22626|-0.0069809 / -0.0068952 / -0.0074039|-0.0604294 / -0.0094448|
|2024-10-01|mean|0.4650846|0.2344598|0.5842320|0.22479 / 0.54389 / 0.23132|-0.0040577 / -0.0039720 / -0.0044806|-0.0628223 / -0.0118377|
|2025-01-01|F|0.7302256|0.4276304|1.0065585|0.12291 / 0.75000 / 0.12709|||
|2025-01-01|A|0.7297036|0.2284122|0.7074701|0.26579 / 0.44865 / 0.28556|||
|2025-01-01|42|0.7167094|0.1991360|0.6570587|0.26884 / 0.39115 / 0.34000|-0.0135162 / -0.0129941 / -0.0135537|-0.2284944 / -0.0292762|
|2025-01-01|123|0.7079598|0.2036061|0.6593890|0.26695 / 0.41454 / 0.31851|-0.0222658 / -0.0217437 / -0.0223033|-0.2240244 / -0.0248061|
|2025-01-01|456|0.7309990|0.1896176|0.6499259|0.26348 / 0.36517 / 0.37135|+0.0007734 / +0.0012954 / +0.0007358|-0.2380128 / -0.0387946|
|2025-01-01|mean|0.7185561|0.1974532|0.6554579|0.26642 / 0.39029 / 0.34329|-0.0116695 / -0.0111475 / -0.0117071|-0.2301772 / -0.0309590|
|2025-04-01|F|0.5455352|0.3352266|0.7756075|0.12462 / 0.75000 / 0.12539|||
|2025-04-01|A|0.5471821|0.2467710|0.6437476|0.27717 / 0.43121 / 0.29163|||
|2025-04-01|42|0.5586334|0.2227711|0.6134733|0.32165 / 0.38886 / 0.28949|+0.0130982 / +0.0114513 / +0.0131789|-0.1124555 / -0.0240000|
|2025-04-01|123|0.5321314|0.2261458|0.6052845|0.29496 / 0.41788 / 0.28716|-0.0134038 / -0.0150507 / -0.0133231|-0.1090807 / -0.0206252|
|2025-04-01|456|0.5287005|0.2144854|0.5860784|0.28331 / 0.42539 / 0.29130|-0.0168347 / -0.0184816 / -0.0167540|-0.1207412 / -0.0322856|
|2025-04-01|mean|0.5398218|0.2211341|0.6016120|0.29997 / 0.41071 / 0.28932|-0.0057134 / -0.0073603 / -0.0056327|-0.1140925 / -0.0256369|
|pooled|F|0.5932875|0.3593389|0.8356521|0.12307 / 0.75000 / 0.12693|||
|pooled|A|0.5925323|0.2391364|0.6549708|0.25883 / 0.46514 / 0.27603|||
|pooled|42|0.5913650|0.2214611|0.6278742|0.25736 / 0.45933 / 0.28331|-0.0019225 / -0.0011673 / -0.0023144|-0.1378778 / -0.0176753|
|pooled|123|0.5843104|0.2240445|0.6282220|0.25114 / 0.47834 / 0.27052|-0.0089772 / -0.0082219 / -0.0093691|-0.1352944 / -0.0150919|
|pooled|456|0.5867806|0.2172701|0.6192955|0.24725 / 0.46021 / 0.29254|-0.0065069 / -0.0057517 / -0.0068989|-0.1420688 / -0.0218663|
|pooled|mean|0.5874853|0.2209253|0.6251306|0.25192 / 0.46596 / 0.28212|-0.0058022 / -0.0050470 / -0.0061941|-0.1384136 / -0.0182112|

# HH-08 ETH forward test

The [protocol](HH08.md) was pushed and verified at
2d2fd8ad643372960c9115aafb612e172c55c22b before accessing any new
observations. Base 56964cbee53cbf53fe3a24643a54d70fec1d5c96.
HH-07 replay reproduced pooled frequency Brier 0.5203393.
The initial synthetic test expected 46 closes on day one. Corrected the
fixture before freeze to 47 on days 1 and 30 and 48 on intervening days,
using forecast close UTC. All 70 offline tests passed including replay.

## Forward findings

Dependable directional improvement was not established. The network lost
to all three controls pooled and all three seeds lost to activity.
Only August and September improved versus activity (2/6 required ≥4).
Each omission still gave a negative direction difference. The pooled
improvement was −0.00036569 with descriptive 95% day bootstrap interval
[−0.00113097, +0.00033669]. All three decision conditions failed.

Large-move Brier improved in all six months, pooled gain +0.00438069
[+0.00294681, +0.00588330]. Mean large probability was 26.27% against
27.27% observed. December overpredicted by 3.49 percentage points while
November underpredicted by 3.38. Mean probabilities alone cannot establish
calibration across probability levels. The 684 selected forecasts also
lost on direction versus activity. Selection is secondary.

The 10,000 within-month day resamples keep losses paired across controls
and seeds. They describe these six months and may miss dependence across
days. Training histories overlap. Seeds share market observations.
This test establishes no profitability or generalization to other periods.

## Execution and integrity

Verified six official ETHUSDT USD-M 5m ZIPs against their checksums,
schema and exact contiguous UTC grid. Acquisition and validation took
7.144 s. No gaps, duplicates or revisions encountered. All 52,992 candles
July 1 through December 31, 2025 inclusive are consumed, including four
unscored 31sts. June 2025 served only as history. January 2026 onward
remains reserved. HH-04 manifest and limits unchanged.

One offline run took 210.776 s. Six chronological 730-day refits × three
seeds gave 18 fresh fits of 210,223 examples each, 1,438 evaluation
times per 30-day month and 8,628 distinct times per seed. All models
and controls saved before monthly evaluation. All checkpoint and forecast
reloads matched. No interruptions, repeats or post-freeze changes to code
or assumptions. Separately read raw ZIP closes and historical Parquet,
recomputed thresholds, returns, labels, activity masks, pooled, monthly,
subset and omission scores, and both intervals using day multiplicities.
All matched. All 741 earlier file hashes matched before and after.
Local data/hh08 holds access log, freeze, manifest, inputs, run config,
losses, models, controls, forecasts, results, checks and hashes.

### Paired improvements

Activity loss minus network loss, averaged across seeds at each close.
LOO excludes the named month. Coverage uses all closes and, separately,
the 1,102 eligible per month after warm-up.

|Month|Direction|Size|LOO direction|LOO size|Selected|All %|Eligible %|
|---|---:|---:|---:|---:|---:|---:|---:|
|2025-07|-0.00115633|+0.00417455|-0.00020757|+0.00442192|143|9.94|12.98|
|2025-08|+0.00130882|+0.00774672|-0.00070060|+0.00370748|122|8.48|11.07|
|2025-09|+0.00072740|+0.00289888|-0.00058431|+0.00467705|126|8.76|11.43|
|2025-10|-0.00120563|+0.00484151|-0.00019771|+0.00428852|111|7.72|10.07|
|2025-11|-0.00140998|+0.00289534|-0.00015684|+0.00467776|98|6.82|8.89|
|2025-12|-0.00045845|+0.00372714|-0.00034714|+0.00451140|84|5.84|7.62|
|pooled|-0.00036569|+0.00438069|||684|7.93|10.34|

### Scores and calibration

Lower losses are better. Z is zero direction only. F is training frequency,
A is activity only. Mean averages the three seed scores. Large is mean
DOWN plus UP probability. Actual is the observed large fraction, also
equal to Z loss. Brier sums all three squared class errors per forecast.

#### All forecasts

|Period|Run|Direction|Size|Brier|Large|Actual|
|---|---|---:|---:|---:|---:|---:|
|2025-07|Z|0.30250348||||0.302503|
|2025-07|F|0.30240020|0.21375161|0.47182752|0.250001|0.302503|
|2025-07|A|0.30194874|0.19616950|0.44522863|0.291839|0.302503|
|2025-07|42|0.30355195|0.19234476|0.44029311|0.277029|0.302503|
|2025-07|123|0.30268149|0.19209520|0.43948354|0.277495|0.302503|
|2025-07|456|0.30308177|0.19154491|0.43885826|0.283756|0.302503|
|2025-07|mean|0.30310507|0.19199496|0.43954497|0.279427|0.302503|
|2025-08|Z|0.34005563||||0.340056|
|2025-08|F|0.34005929|0.23252760|0.51882105|0.250001|0.340056|
|2025-08|A|0.34016110|0.22009373|0.50022114|0.315755|0.340056|
|2025-08|42|0.33843262|0.21298585|0.48869509|0.311963|0.340056|
|2025-08|123|0.33925922|0.21333891|0.48963797|0.313944|0.340056|
|2025-08|456|0.33886501|0.21071627|0.48550691|0.316502|0.340056|
|2025-08|mean|0.33885228|0.21234701|0.48794666|0.314136|0.340056|
|2025-09|Z|0.18497914||||0.184979|
|2025-09|F|0.18507309|0.15498972|0.32502113|0.250001|0.184979|
|2025-09|A|0.18479894|0.13723928|0.29825839|0.199545|0.184979|
|2025-09|42|0.18394561|0.13464881|0.29394602|0.196562|0.184979|
|2025-09|123|0.18400589|0.13365307|0.29248255|0.178944|0.184979|
|2025-09|456|0.18426311|0.13471934|0.29421056|0.185519|0.184979|
|2025-09|mean|0.18407154|0.13434041|0.29354638|0.187008|0.184979|
|2025-10|Z|0.28372740||||0.283727|
|2025-10|F|0.28376304|0.20436362|0.44842695|0.250001|0.283727|
|2025-10|A|0.28406162|0.18375514|0.41766352|0.267516|0.283727|
|2025-10|42|0.28522064|0.17857956|0.41047966|0.269081|0.283727|
|2025-10|123|0.28444510|0.17957380|0.41158325|0.264990|0.283727|
|2025-10|456|0.28613601|0.17858754|0.41094931|0.275095|0.283727|
|2025-10|mean|0.28526725|0.17891363|0.41100407|0.269722|0.283727|
|2025-11|Z|0.34492350||||0.344924|
|2025-11|F|0.34500999|0.23496153|0.52494728|0.250001|0.344924|
|2025-11|A|0.34527302|0.20804626|0.48470589|0.312315|0.344924|
|2025-11|42|0.34533741|0.20402371|0.47870426|0.316821|0.344924|
|2025-11|123|0.34696893|0.20541905|0.48161304|0.304034|0.344924|
|2025-11|456|0.34774267|0.20600999|0.48288632|0.312502|0.344924|
|2025-11|mean|0.34668300|0.20515091|0.48106787|0.311119|0.344924|
|2025-12|Z|0.18011127||||0.180111|
|2025-12|F|0.18010291|0.15255580|0.31888515|0.250001|0.180111|
|2025-12|A|0.18013008|0.13606517|0.29416279|0.216211|0.180111|
|2025-12|42|0.18051579|0.13225262|0.28863683|0.213000|0.180111|
|2025-12|123|0.18029378|0.13197426|0.28810827|0.211648|0.180111|
|2025-12|456|0.18095601|0.13278721|0.28965883|0.220324|0.180111|
|2025-12|mean|0.18058853|0.13233803|0.28880131|0.214991|0.180111|
|pooled|Z|0.27271674||||0.272717|
|pooled|F|0.27273475|0.19885831|0.43465485|0.250001|0.272717|
|pooled|A|0.27272892|0.18022818|0.40670673|0.267197|0.272717|
|pooled|42|0.27283400|0.17580588|0.40012583|0.264076|0.272717|
|pooled|123|0.27294240|0.17600905|0.40048477|0.258509|0.272717|
|pooled|456|0.27350743|0.17572754|0.40034503|0.265616|0.272717|
|pooled|mean|0.27309461|0.17584749|0.40031854|0.262734|0.272717|

#### Activity subset

|Period|Run|Direction|Size|Brier|Large|Actual|
|---|---|---:|---:|---:|---:|---:|
|2025-07|Z|0.51748252||||0.517483|
|2025-07|F|0.51700777|0.32124062|0.74036482|0.250001|0.517483|
|2025-07|A|0.51133528|0.24029961|0.61611706|0.527671|0.517483|
|2025-07|42|0.50894587|0.23817354|0.61173325|0.457636|0.517483|
|2025-07|123|0.50663642|0.23116927|0.60007211|0.479174|0.517483|
|2025-07|456|0.51323984|0.23357299|0.60697941|0.488840|0.517483|
|2025-07|mean|0.50960738|0.23430527|0.60626159|0.475216|0.517483|
|2025-08|Z|0.48360656||||0.483607|
|2025-08|F|0.48347973|0.30430272|0.69819395|0.250001|0.483607|
|2025-08|A|0.48327006|0.25121719|0.61846082|0.547846|0.483607|
|2025-08|42|0.47228370|0.23001390|0.58116270|0.514041|0.483607|
|2025-08|123|0.47906799|0.23696073|0.59497508|0.502831|0.483607|
|2025-08|456|0.47462326|0.23003915|0.58237035|0.506268|0.483607|
|2025-08|mean|0.47532498|0.23233793|0.58616938|0.507713|0.483607|
|2025-09|Z|0.46031746||||0.460317|
|2025-09|F|0.46071332|0.29265823|0.66934400|0.250001|0.460317|
|2025-09|A|0.45917950|0.24193084|0.59248600|0.434140|0.460317|
|2025-09|42|0.44897070|0.23987333|0.58429534|0.403099|0.460317|
|2025-09|123|0.44575875|0.23491096|0.57524582|0.384512|0.460317|
|2025-09|456|0.44969926|0.24155938|0.58718870|0.376157|0.460317|
|2025-09|mean|0.44814290|0.23878122|0.58224328|0.387923|0.460317|
|2025-10|Z|0.59459459||||0.594595|
|2025-10|F|0.59460134|0.35979648|0.83699539|0.250001|0.594595|
|2025-10|A|0.59375226|0.23972885|0.65646940|0.525035|0.594595|
|2025-10|42|0.60170282|0.23961045|0.66026708|0.551897|0.594595|
|2025-10|123|0.60695684|0.24816303|0.67572296|0.516464|0.594595|
|2025-10|456|0.62404305|0.23625588|0.66640535|0.546279|0.594595|
|2025-10|mean|0.61090090|0.24134312|0.66746513|0.538213|0.594595|
|2025-11|Z|0.57142857||||0.571429|
|2025-11|F|0.57183633|0.34821352|0.80823845|0.250001|0.571429|
|2025-11|A|0.57715984|0.24576426|0.65722631|0.541996|0.571429|
|2025-11|42|0.57814979|0.24028818|0.64950718|0.574694|0.571429|
|2025-11|123|0.58426116|0.24273746|0.65623677|0.540079|0.571429|
|2025-11|456|0.58662465|0.24308142|0.65793445|0.566712|0.571429|
|2025-11|mean|0.58301187|0.24203569|0.65455947|0.560495|0.571429|
|2025-12|Z|0.38095238||||0.380952|
|2025-12|F|0.38099859|0.25297588|0.56996311|0.250001|0.380952|
|2025-12|A|0.38256756|0.23622168|0.54561630|0.510874|0.380952|
|2025-12|42|0.38812500|0.22163002|0.52650753|0.496710|0.380952|
|2025-12|123|0.37898342|0.22237536|0.52305476|0.489000|0.380952|
|2025-12|456|0.39156849|0.22585172|0.53456182|0.538229|0.380952|
|2025-12|mean|0.38622564|0.22328570|0.52804137|0.507980|0.380952|
|pooled|Z|0.50438596||||0.504386|
|pooled|F|0.50440220|0.31469238|0.72423967|0.250001|0.504386|
|pooled|A|0.50371396|0.24273691|0.61596235|0.513602|0.504386|
|pooled|42|0.50148885|0.23553578|0.60404810|0.494517|0.504386|
|pooled|123|0.50222999|0.23622674|0.60545511|0.481940|0.504386|
|pooled|456|0.50820057|0.23526334|0.60699529|0.497735|0.504386|
|pooled|mean|0.50397314|0.23567529|0.60549950|0.491397|0.504386|

# HH-09 frozen asset ranking

**Insufficient evidence for better ranking.** At 5,752 shared closes the
network hit 36.8567% versus 37.5869% for historical range percentile.
The primary gain was −0.7302 percentage points with a paired descriptive
95% day bootstrap interval of [−1.2861, −0.1678]. Only April won (1/4).
All three seeds lost pooled. The network also trailed range probability
by 0.3129 pp and beat uniform by 9.3228 pp. The secondary probability
score cannot change the primary decision.

## Ranking results

Hit rates in percent. Each seed ranks independently. Network averages
hit credits across seeds at each close. Gain subtracts range percentile.

|UTC start|Seed 42|123|456|Network|Percentile|Probability|Uniform|Gain pp|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|2024-07-01|41.099|39.986|40.682|40.589|42.142|42.072|30.998|−1.553|
|2024-10-01|26.495|26.495|26.704|26.565|27.677|26.565|20.428|−1.113|
|2025-01-01|46.871|47.357|47.079|47.102|47.775|46.036|32.945|−0.672|
|2025-04-01|33.310|33.171|33.032|33.171|32.754|34.006|25.765|+0.417|
|Pooled|36.944|36.752|36.874|36.857|37.587|37.170|27.534|−0.730|

The seeds earned 2,125, 2,114 and 2,121 hits, respectively, versus
2,162 and 2,138 for the range rules. Seed gains vs percentile were
−0.643, −0.834 and −0.713 pp. All methods retained the 2,654 closes
with no events and the 523 with all four events.

Selection shares in percent, with counts of differing choices out of
5,752 against each range rule. There were zero top ties in every period
for all five rankings. At least one seed differed from percentile at
2,023 closes. Across seed choices the disagreement rates were 23.78%
vs percentile and 29.30% vs probability.

|Method|BTC|SOL|BNB|XRP|Different vs percentile|Different vs probability|
|---|---:|---:|---:|---:|---:|---:|
|42|29.69|13.07|9.49|47.74|1367|1654|
|123|29.50|12.83|10.14|47.53|1416|1754|
|456|29.52|13.80|10.07|46.61|1320|1648|
|Network mean|29.57|13.24|9.90|47.29|—|—|
|Percentile|30.77|13.14|9.06|47.03|0|1111|
|Probability|30.91|12.97|8.57|47.55|1111|0|

XRP accounted for nearly half of selections. BTC and XRP accounted
for the deficit, partly offset by SOL and BNB. Contribution is the
mean difference in hit credit assigned to that coin vs percentile,
in pp across all closes. Fixed hit rates are context only. Size Brier
averages individual seed losses across all coin-time pairs. Lower is
better. The network improved Brier on all four assets while losing
the forced choice comparison.

|Coin|Fixed hit %|Contribution pp|Network Brier|Range probability Brier|
|---|---:|---:|---:|---:|
|BTC|30.720|−0.6085|0.185449|0.186857|
|SOL|24.583|+0.1796|0.161274|0.162942|
|BNB|21.975|+0.4346|0.151163|0.151961|
|XRP|32.858|−0.7360|0.184907|0.185572|
|Pooled|—|−0.7302|0.170698|0.171833|

Training absolute return thresholds c in pp, rounded for display only.
Events strictly exceed c in magnitude in either direction.

|UTC start|BTC|SOL|BNB|XRP|
|---|---:|---:|---:|---:|
|2024-07-01|0.271816|0.622209|0.332815|0.407709|
|2024-10-01|0.264428|0.606901|0.325307|0.399608|
|2025-01-01|0.279173|0.608008|0.333203|0.419580|
|2025-04-01|0.286265|0.610344|0.341062|0.449438|

## Ranking verification

Verified origin and HH-08 base 4fa4e9f12570d7ef13b6d6a2078fc42bc335e45d.
Committed the [protocol](HH09.md), code and six focused tests at
89424ccb2502ecfed4d8abd8a798f23909acf0cb before non-ETH scoring.
Run `.venv/bin/python ranking.py` offline. Used the existing environment
and the sole successful HH-07 run, checked against the HH-08 pre-run
hashes. No downloads, refits, tuning or changes to earlier experiments.

An initial source check stopped before transfer. HH-07 config recorded
a probabilities.py SHA256 starting 625b397f, while the published HH-07
commit, HH-08 source record and working file agree on 4768d499.
The earlier source was unavailable to identify the edit. Pinned the
published file and original run separately. The 12 frozen models
reproduced all training statistics, timestamps, targets, labels,
controls, selections, 17,256 ETH vectors and both pooled score tables
exactly. Pooled size Brier was 0.19740777575256674. Sandbox DNS and
read-only Git metadata required elevated Git commands.

Verified the pinned manifest, hashes and candle quality for 170 monthly
partitions through April 2025. Checked aligned grids, 210,223 history
windows and 1,438 evaluation times per asset and period. Saved 69,024
transferred vectors and 23,008 outcomes. Independently verified direct
close returns, labels, range ranks via convolution and binary search,
decile probabilities, choices and pooled hits via loops, and the paired
interval via sampled day multiplicities. Days 1 and 30 had 47 closes
each, others 48. All 76 tests passed with
`.venv/bin/python -m unittest -vb`, including all 70 earlier tests.

Two fresh data/hh09/run-* directories matched byte for byte except
runtime.json. Elapsed times from main were 2.222 and 2.229 seconds,
peak RSS 691,984 and 686,724 KiB. All 814 earlier data files matched
before and after both runs, including HH-08. No ranking run errors.

These reused development dates have overlapping histories, correlated
coins and shared observations across seeds. Resampling days within periods
can miss dependence across days. The event is relative to each coin's
history. Forced selection implies no quota or trading signal. No claim
about direction, profitability, independent periods or 100-coin performance.
January 2026 onward remains reserved.

# HH-10 relative returns

**The shared network failed the criteria for an independent test.**
It ordered signed 30-minute returns correctly 50.8992% of the time,
including half credit for ties. The 48-parameter linear control did
slightly better at 50.9446%. The primary paired difference was
−0.0454 percentage points with a descriptive 95% UTC day bootstrap
interval of [−0.5604, +0.4717]. It includes zero, so the data leave
the relative advantage uncertain.

- The network cleared the comparison with equal scores, +0.8992 pp
  [+0.3681, +1.4268]. Both models exceeded 50% in all four periods.
- The network beat linear in October and April only (2/4 required ≥3).
  July favored linear for every seed and October favored the network
  for every seed. Only seed 456 favored the network pooled.
- The network missed the requirement to beat every fixed reference.
  Ranking the past hour in reverse reached 52.0022%, ahead of both
  models. It led in three periods and trailed both in April.

## Pair accuracy and gains

Each row uses the same six pairs per close. Accuracy in percent, gain in
percentage points. Majority uses training wins per pair. Hour scores
the last completed hour's signed return. Reverse negates that score.

|UTC start|Equal|Majority|Hour|Reverse|Linear|Network|N − L pp|
|---|---:|---:|---:|---:|---:|---:|---:|
|2024-07-01|50.0000|49.6407|47.4038|52.5962|51.4140|50.2898|-1.1242|
|2024-10-01|50.0000|50.2086|47.0561|52.9439|50.5331|51.3715|+0.8384|
|2025-01-01|50.0000|50.5795|48.3194|51.6806|51.0508|50.9852|-0.0657|
|2025-04-01|50.0000|50.7997|49.2119|50.7881|50.7804|50.9504|+0.1700|
|pooled|50.0000|50.3071|47.9978|52.0022|50.9446|50.8992|-0.0454|

Pooled accuracy gains against fixed references in percentage points
are shown below. The local results also include each comparison
by period and seed.

|Model|Equal|Majority|Hour|Reverse|
|---|---:|---:|---:|---:|
|Linear|+0.9446|+0.6375|+2.9468|−1.0576|
|Network|+0.8992|+0.5921|+2.9014|−1.1030|

### Paired seed results

L is the linear control and N the network. Differences use unrounded
credits on the same closes. Fixed references are shared across seeds.

|UTC start|Seed|Linear %|Network %|N − L pp|L − 50 pp|N − 50 pp|
|---|---:|---:|---:|---:|---:|---:|
|2024-07-01|42|51.9471|50.4172|-1.5299|+1.9471|+0.4172|
|2024-07-01|123|51.3792|50.3941|-0.9852|+1.3792|+0.3941|
|2024-07-01|456|50.9156|50.0580|-0.8577|+0.9156|+0.0580|
|2024-10-01|42|50.7418|51.3329|+0.5911|+0.7418|+1.3329|
|2024-10-01|123|50.2666|51.3676|+1.1011|+0.2666|+1.3676|
|2024-10-01|456|50.5911|51.4140|+0.8229|+0.5911|+1.4140|
|2025-01-01|42|50.9620|50.7186|-0.2434|+0.9620|+0.7186|
|2025-01-01|123|51.5183|51.6342|+0.1159|+1.5183|+1.6342|
|2025-01-01|456|50.6722|50.6027|-0.0695|+0.6722|+0.6027|
|2025-04-01|42|50.7534|51.1242|+0.3709|+0.7534|+1.1242|
|2025-04-01|123|51.1242|50.8809|-0.2434|+1.1242|+0.8809|
|2025-04-01|456|50.4636|50.8461|+0.3825|+0.4636|+0.8461|
|pooled|42|51.1011|50.8982|-0.2028|+1.1011|+0.8982|
|pooled|123|51.0721|51.0692|-0.0029|+1.0721|+1.0692|
|pooled|456|50.6606|50.7302|+0.0695|+0.6606|+0.7302|

### Secondary realized return differences

Mean return of the highest scored coin less that of the lowest, in pp.
Split ties at either end, then average the three model seed results.
These close-to-close differences provide no evidence of executable fills
or net profit. They cannot change the decision.

|UTC start|Hour|Reverse|Linear|Network|
|---|---:|---:|---:|---:|
|2024-07-01|-0.026987|+0.026987|+0.010683|-0.001710|
|2024-10-01|-0.014891|+0.014891|+0.001296|+0.014968|
|2025-01-01|-0.042012|+0.042012|+0.028120|+0.014463|
|2025-04-01|+0.003362|-0.003362|+0.005159|+0.006576|
|pooled|-0.020132|+0.020132|+0.011314|+0.008574|

## HH-10 execution and verification

Verified origin and HH-09 base abcf573e209b8927f38e668389c2b0e6f9d28a58.
Pushed [protocol](HH10.md), code and tests and verified freeze
`3c8965e047dc577c23f740807d179235c4132a9c` with `git ls-remote`
before any market fit. Reproduce offline with `.venv/bin/python relative.py`.
The fresh ignored run recorded that commit, the protocol, fixed settings,
23 source and protocol hashes, pinned manifest and 136 monthly Parquet
hashes before training. Python 3.14.4, NumPy 2.5.5, Polars 2.2.0,
Torch 2.16.0+cpu. Runtime and the earlier file inventory are separate
from the reproducibility configuration. SHA256 digests follow.

- config.json `ec1951b7b55769c2671a3737889a2826a1507ed641f2e6c4d1629ca12d461d38`
- results.json `1482b752d1f85f519b46f34c283cf7311890dd98af7f03b59c73535020919309`

Checked schemas, candle quality, exact synchronized timestamps and
partition boundaries for BTC, SOL, BNB and XRP against USDT. Each period
used 35,038 training and 1,438 evaluation times with stride six. Each
epoch used 548 batches including a final 30 timestamps. All 12 linear
and 12 network fits ran serially with one Torch thread, 30 epochs and
paired shuffles. One real run, no failures, technical fixes or repeats.
Elapsed time from main was 55.320 s, peak RSS 793,628 KiB. Training
statistics, returns, timestamps, all 720 epoch losses, checkpoints,
evaluation scores and results are local only.

All 24 strict CPU reloads matched exactly. A separate process rebuilt
features, training statistics, signed returns, hour returns and close
grids from Parquet and matched all saved model scores on reload.
Simple loops verified paired gain, fixed references and realized return
differences. There were 34,512 pairs per seed, 12 actual ties, six hour
ties and no model score ties. All remained in the comparison. Checked
both intervals independently via day multiplicities with 47 forecasts
on days 1 and 30 and 48 otherwise. All source and input hashes and 862
earlier data files matched after execution. All 82 offline tests passed
with `.venv/bin/python -m unittest -vb`, including the 76 earlier tests.
Synthetic checks included an end-to-end run before the freeze.

Inference is limited to 5,752 shared development closes. Pairs share
coins, seeds share observations and training histories overlap. Resampling
days within four reused periods can miss cross-day dependence. No fresh
period was evaluated. January 2026 onward remains reserved.
