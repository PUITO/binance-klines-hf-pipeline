# Binance Klines Daily Pipeline to Hugging Face

Automated daily fetch of Binance Spot klines for intervals **3m, 5m, 15m, 30m** (note: native 10m is not supported by Binance; 15m is used instead).

Data is organized **by year** into compressed Parquet files for efficient storage and loading:

```
{year}/{SYMBOL}_{interval}.parquet
```

Example: `2026/BTCUSDT_3m.parquet`

## Features
- Downloads from official `data.binance.vision` daily archives (more reliable and complete than REST for bulk).
- Appends only new daily data to the corresponding yearly file.
- Optimized storage: float32 for prices/volumes, int64 timestamps, zstd compression.
- Deduplication by `open_time`.
- Automatically creates/updates the Hugging Face dataset: **https://huggingface.co/datasets/puito123/binance-klines-yearly**

## Setup for automatic daily runs

1. Use this repo: https://github.com/PUITO/binance-klines-hf-pipeline

2. Add repository secret:
   - Go to Settings → Secrets and variables → Actions
   - New repository secret: `HF_TOKEN` = your Hugging Face access token (with write permission to the dataset)

3. The workflow runs every day at 03:00 UTC. You can also trigger it manually from the Actions tab.

## Manual run / backfill

```bash
export HF_TOKEN=hf_your_token_here
pip install -r requirements.txt
python update_klines.py --date 2026-12-23
```

For historical backfill, you can loop over dates or modify the script to process monthly files.

## Configuration

Edit `SYMBOLS` and `INTERVALS` lists in `update_klines.py` to add more trading pairs.

## Data schema (Parquet)

| Column             | Type     | Description                  |
|--------------------|----------|------------------------------|
| open_time          | int64    | Open time (ms)               |
| open, high, low, close | float32 | Prices                       |
| volume             | float32  | Base asset volume            |
| close_time         | int64    | Close time (ms)              |
| quote_volume       | float32  | Quote asset volume           |
| trades             | int32    | Number of trades             |
| taker_buy_base     | float32  | Taker buy base volume        |
| taker_buy_quote    | float32  | Taker buy quote volume       |

## Loading example

```python
import pandas as pd
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="puito123/binance-klines-yearly",
    filename="2026/BTCUSDT_3m.parquet",
    repo_type="dataset",
)
df = pd.read_parquet(path)
print(df.head())
```

Or stream with `datasets` library if configured as a dataset.

---
Data source: Binance public data (data.binance.vision). Use at your own risk; subject to Binance terms.
