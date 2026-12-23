# High Hopes

The long-term goal is a compact model that learns relationships from historical
data across 100+ cryptocurrencies and identifies potentially profitable trades.
Allow future support for spot, futures, stocks and other markets. The eventual
model must fit in 8 GB VRAM.

## Local development

Ubuntu 26.04 LTS, Ryzen 5 9600X, 16 GB RAM, Python 3.14. GPU unavailable.
Use .venv/bin/python for every Python operation. Prefer the standard library,
unittest and Polars. Keep code small and readable. Work inside this project
only. Record decisions and actual results in PROGRESS.md.

## HH-01 data pipeline

Run `.venv/bin/python pilot.py` for Binance USD-M perpetual futures, June 2025
UTC, 5-minute candles for BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT and XRPUSDT.
Run `.venv/bin/python -m unittest -vb` for offline tests.

Preserve original ZIPs and official checksums. Verify each input on every run.
Reject invalid records and gaps. Never fabricate or silently repair candles.
Keep data and secrets out of Git. Separate live results from offline tests.
No GUI, database server, Docker, credentials, trading execution, indicators,
strategies or machine learning in the data pipeline.

## HH-02 controlled experiment

HH-02 used the fixed CPU comparison recorded in PROGRESS.md. Preserve
the HH-01 dataset and all HH-02 artifacts.

## HH-03 frozen evaluation

June 26–30, 2025 UTC is consumed test data. Never treat it as untouched
in future development. Reproduce frozen inference with
`.venv/bin/python evaluate.py`. No retraining, tuning or trading.

## HH-04 historical collection

Run `.venv/bin/python historical.py` for July 2022 through June 2025 UTC.
Keep data/historical isolated from all prior data. Preserve all frozen
artifacts. Check saved SHA256 on every run and use --refresh for an upstream
comparison. Investigate differences and never silently replace inputs.
HH-08 consumed July through December 2025. See HH-05 below.

## Delivery

The repository is public. For each explicitly authorized future milestone,
create a separate Git branch, review staged source, tests and documentation
for secrets and artifacts, and push to ZavierAhmed/HighHopes only with
authorization. Verify the branch SHA against git ls-remote. Never force
push or merge without explicit authorization.

## HH-04A and HH-05

Preserve conflicting checksum evidence and cached files. Recheck revisions
explicitly with --refresh. Run .venv/bin/python history_experiment.py only
in a fresh output workspace with the pinned full HH-04 cache. Preserve
data/hh05 and all earlier artifacts locally. The four 30-day windows
starting July and October 2024 and January and April 2025 are development
evaluation. Keep the fixed protocol, paired seeds and training-only
normalization. See HH-06 and HH-08 below.

## HH-06 selective forecasts

Run `.venv/bin/python selective.py` offline against the successful data/hh05
and pinned HH-04 ETH inputs. Preserve all prior runs. Keep the 336-forecast
past-only rule and paired seeds fixed. Write only under ignored data/hh06.
These periods remain development data. See HH-07 below.

## HH-07 ETH probabilities

Run `.venv/bin/python probabilities.py` offline with pinned HH-04 ETH and
successful HH-05 forecasts. Preserve prior runs. Write only to fresh ignored
data/hh07/run-* folders. Verify the activity benchmark before fitting.
Keep the 12 fits, training-only thresholds and controls fixed. Score direction
on all rows first. The 443 selected closes are secondary. These four periods
remain development data. See HH-08 below.

## HH-08 ETH forward test

Preserve data/hh08 and all earlier inputs and outputs. The full July through
December 2025 ETH months have been accessed, including unscored days.
January 2026 onward remains reserved. Keep the HH-04 date guard unchanged.
See HH08.md for the frozen protocol and separate-checkout reproduction.
Do not repeat fits in this workspace. See HH-09 below.

## HH-09 frozen asset ranking

Run `.venv/bin/python ranking.py` offline with the pinned HH-04 cache
and original HH-07 run. Preserve all prior files and data/hh09/run-*
directories. See HH09.md for the fixed comparison. Require exact ETH
replay before transfer. No fitting, tuning or new data. These four
periods remain development data. January 2026 onward remains reserved.
See HH-10 below.

## HH-10 relative returns

Preserve the single frozen run and all earlier artifacts. For reproduction
in a separate checkout run `.venv/bin/python relative.py` offline with
the pinned HH-04 cache and existing CPU environment. See HH10.md. Use
stride six in both partitions and keep all four coins together. No new
dates. The four periods remain development data. January 2026 onward
remains reserved. Stop at HH-10.
