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
