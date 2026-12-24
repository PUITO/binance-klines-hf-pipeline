#!/usr/bin/env python3
"""
Daily updater for Binance Spot Klines (3m, 5m, 15m, 30m).
Downloads daily data from data.binance.vision, appends to yearly Parquet files
(optimized storage: float32 prices/volumes, int64 timestamps, zstd compression),
and uploads/updates the Hugging Face dataset.

Note: Binance does not support native 10m interval. Using 15m instead of 10m.
If 10m is required, resampling from 5m can be added later.

Structure on HF:
  {year}/{symbol}_{interval}.parquet

Usage:
  python update_klines.py --date 2026-12-23   # specific date (yesterday by default)
  HF_TOKEN env var required.
"""

import os
import sys
import argparse
import zipfile
import io
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

# Configuration
HF_USERNAME = "puito123"
HF_DATASET = "binance-klines-yearly"
HF_REPO_ID = f"{HF_USERNAME}/{HF_DATASET}"

INTERVALS = ["3m", "5m", "15m", "30m"]  # 10m not supported by Binance; 15m used
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT"
]  # Configurable; expand as needed

BASE_URL = "https://data.binance.vision/data/spot/daily/klines"

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
]

DTYPES = {
    "open_time": "int64",
    "open": "float32",
    "high": "float32",
    "low": "float32",
    "close": "float32",
    "volume": "float32",
    "close_time": "int64",
    "quote_volume": "float32",
    "trades": "int32",
    "taker_buy_base": "float32",
    "taker_buy_quote": "float32",
    "ignore": "int32",
}


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required")
    return token


def download_daily_zip(symbol: str, interval: str, date_str: str) -> Optional[pd.DataFrame]:
    """Download and parse daily zip for a symbol/interval/date. Returns None if 404."""
    url = f"{BASE_URL}/{symbol}/{interval}/{symbol}-{interval}-{date_str}.zip"
    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 404:
            print(f"  [skip] No data yet: {url}")
            return None
        resp.raise_for_status()
    except Exception as e:
        print(f"  [error] Download failed for {url}: {e}")
        return None

    try:
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as f:
                # Handle possible header in newer files
                first_line = f.readline().decode("utf-8").strip()
                f.seek(0)
                has_header = not first_line.split(",")[0].isdigit()
                df = pd.read_csv(
                    f,
                    header=0 if has_header else None,
                    names=COLUMNS if not has_header else None,
                    dtype=str,  # read as str then convert
                )
                if has_header:
                    df.columns = COLUMNS
        # Convert types
        for col, dtype in DTYPES.items():
            if col in df.columns:
                if dtype.startswith("float"):
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(dtype)
                elif dtype.startswith("int"):
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(dtype)
        # Drop ignore if present
        if "ignore" in df.columns:
            df = df.drop(columns=["ignore"])
        # Ensure open_time is unique and sorted
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        return df
    except Exception as e:
        print(f"  [error] Parse failed for {url}: {e}")
        return None


def load_existing_year(api: HfApi, token: str, year: int, symbol: str, interval: str) -> Optional[pd.DataFrame]:
    """Download existing yearly parquet from HF if it exists."""
    path_in_repo = f"{year}/{symbol}_{interval}.parquet"
    try:
        local_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=path_in_repo,
            repo_type="dataset",
            token=token,
        )
        df = pd.read_parquet(local_path)
        print(f"  Loaded existing {path_in_repo} ({len(df)} rows)")
        return df
    except Exception:
        # File does not exist yet
        return None


def save_and_upload(api: HfApi, token: str, year: int, symbol: str, interval: str, df: pd.DataFrame):
    """Save to temp parquet with compression and upload to HF."""
    path_in_repo = f"{year}/{symbol}_{interval}.parquet"
    tmp_path = f"/tmp/{symbol}_{interval}_{year}.parquet"
    df.to_parquet(
        tmp_path,
        index=False,
        compression="zstd",
        engine="pyarrow",
    )
    api.upload_file(
        path_or_fileobj=tmp_path,
        path_in_repo=path_in_repo,
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        token=token,
        commit_message=f"Update {path_in_repo} ({len(df)} rows)",
    )
    print(f"  Uploaded {path_in_repo} ({len(df)} rows, size ~{os.path.getsize(tmp_path)/1024/1024:.2f} MB)")
    os.remove(tmp_path)


def process_date(date_str: str, token: str):
    api = HfApi(token=token)
    # Ensure dataset repo exists
    try:
        api.create_repo(repo_id=HF_REPO_ID, repo_type="dataset", exist_ok=True, private=False)
        print(f"Dataset repo {HF_REPO_ID} ready.")
    except Exception as e:
        print(f"Repo check/create note: {e}")

    year = int(date_str[:4])
    updated = 0

    for symbol in tqdm(SYMBOLS, desc="Symbols"):
        for interval in INTERVALS:
            print(f"\nProcessing {symbol} {interval} for {date_str}")
            new_df = download_daily_zip(symbol, interval, date_str)
            if new_df is None or new_df.empty:
                continue

            existing = load_existing_year(api, token, year, symbol, interval)
            if existing is not None:
                # Append and dedup
                combined = pd.concat([existing, new_df], ignore_index=True)
                combined = combined.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
            else:
                combined = new_df

            # Basic validation
            if combined.empty:
                continue

            save_and_upload(api, token, year, symbol, interval, combined)
            updated += 1

    print(f"\nDone. Updated {updated} symbol-interval files for year {year}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None, help="Date YYYY-MM-DD (default: yesterday UTC)")
    args = parser.parse_args()

    if args.date:
        date_str = args.date
    else:
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        date_str = yesterday.strftime("%Y-%m-%d")

    print(f"Updating data for date: {date_str}")
    token = get_hf_token()
    process_date(date_str, token)


if __name__ == "__main__":
    main()
