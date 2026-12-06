"""Get BTC/USDT 1-minute candles from Binance's free public archive (no account, no API key).

STATUS: DONE (owner for questions: Murli)

Source: https://data.binance.vision  (monthly zip files, one CSV per month)
The downloaded data is saved to data/raw/btcusdt_1m.csv and committed to git, so the
project never depends on the internet after the first download.

Run directly to (re)download:  python -m dss.data_loader
"""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import requests

from dss.config import INTERVAL, MONTHS, RAW_CSV, SYMBOL

URL = "https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
BINANCE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_base_volume", "taker_quote_volume", "ignore",
]


def download_month(month: str, symbol: str = SYMBOL, interval: str = INTERVAL) -> pd.DataFrame:
    """Downloads one month (YYYY-MM) and returns columns: timestamp (UTC), open, high, low, close, volume."""
    url = URL.format(symbol=symbol, interval=interval, month=month)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        with archive.open(archive.namelist()[0]) as f:
            raw = pd.read_csv(f, header=None, names=BINANCE_COLUMNS)
    # Some archive files start with a header row; drop it if present.
    raw = raw[pd.to_numeric(raw["open_time"], errors="coerce").notna()].astype({"open_time": "int64"})
    # Binance spot files use milliseconds before 2025 and microseconds from 2025 on.
    unit = "us" if raw["open_time"].iloc[0] > 10**14 else "ms"
    return pd.DataFrame({
        "timestamp": pd.to_datetime(raw["open_time"], unit=unit, utc=True),
        "open": raw["open"].astype(float),
        "high": raw["high"].astype(float),
        "low": raw["low"].astype(float),
        "close": raw["close"].astype(float),
        "volume": raw["volume"].astype(float),
    })


def download_raw(months: list[str] = MONTHS) -> pd.DataFrame:
    """Downloads all configured months, saves them to RAW_CSV and returns them."""
    frames = []
    for month in months:
        print(f"Downloading {SYMBOL} {INTERVAL} {month} ...")
        frames.append(download_month(month))
    prices = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(RAW_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Saved {len(prices):,} rows to {RAW_CSV}")
    return prices


def load_raw_csv(path=RAW_CSV) -> pd.DataFrame:
    """Loads the saved CSV. Columns: timestamp (UTC datetime), open, high, low, close, volume."""
    prices = pd.read_csv(path)
    prices["timestamp"] = pd.to_datetime(prices["timestamp"], utc=True)
    return prices


if __name__ == "__main__":
    download_raw()
