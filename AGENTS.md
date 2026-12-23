# High Hopes

The long-term goal is a compact model that learns relationships from historical
data across 100+ cryptocurrencies and identifies potentially profitable trades.
Allow future support for spot, futures, stocks and other markets. The eventual
model must fit in 8 GB VRAM.

## Local development

Ubuntu 26.04 LTS, Ryzen 5 9600X, 16 GB RAM, Python 3.14. GPU unavailable.
Use .venv/bin/python for every Python operation. Prefer the standard library,
unittest and Polars. Keep code small and readable. Work inside this project
only and do not push to GitHub. Record decisions and actual results in PROGRESS.md.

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
`.venv/bin/python evaluate.py`. No retraining, tuning, trading or additional
market downloads. Stop at HH-03.
