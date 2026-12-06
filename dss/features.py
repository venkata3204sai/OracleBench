"""Data cleaning + feature engineering.

OWNER: Murli Mohan Sarika
STATUS: STUB. Works, but only 2 features. Replace the TODOs.

CONTRACT (do not change without telling the group; tests/test_contracts.py checks it):
    clean_prices(prices)  -> DataFrame, same columns as input, sorted by time, no duplicate timestamps
    build_features(prices) -> DataFrame with columns:
        timestamp, close, <one column per feature>, target
      - no NaN values
      - target = % change of close HORIZON_MIN minutes ahead
      - a feature at time t may only use data from time t or earlier (no peeking into the future!)
    feature_columns(df)   -> list of the feature column names (everything except timestamp/close/target)
"""
from __future__ import annotations

import pandas as pd

from dss.config import HORIZON_MIN, PRICE_COL, TARGET_COL, TIMESTAMP_COL


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.sort_values(TIMESTAMP_COL).drop_duplicates(subset=TIMESTAMP_COL, keep="last")
    df = df[df[PRICE_COL] > 0]
    # TODO (Murli): handle missing minutes. If minutes are missing, shift(-15) is no longer
    #   "15 minutes ahead". Suggested: reindex to a full 1-minute grid
    #   (pd.date_range(start, end, freq="1min")), forward-fill prices, set volume to 0 for filled rows,
    #   and report how many minutes were filled (good number for the report's data section).
    # TODO (Murli): check for obviously wrong prices (e.g. a candle where high < low).
    return df.reset_index(drop=True)


def build_features(prices: pd.DataFrame, horizon: int = HORIZON_MIN) -> pd.DataFrame:
    df = prices[[TIMESTAMP_COL, PRICE_COL]].copy()
    close = df[PRICE_COL]

    # --- Features (only past/current data) ---
    df["ret_1"] = close.pct_change(1) * 100   # % change over the last minute
    df["ret_5"] = close.pct_change(5) * 100   # % change over the last 5 minutes
    # TODO (Murli): add ~8 more features, for example:
    #   - lagged returns: ret_15, ret_60
    #   - moving-average gaps: (close / close.rolling(5).mean() - 1) * 100, same for 15 and 60
    #   - volatility: ret_1.rolling(15).std(), rolling(60).std()
    #   - RSI(14)
    #   - volume change: volume / volume.rolling(60).mean()  (needs the volume column, pass it through)
    #   - hour of day (crypto trades 24/7, but activity differs by hour)
    #   Never use .shift(-n) or rolling(..., center=True) for features: that peeks into the future.

    # --- Target: % change HORIZON_MIN minutes ahead (this one is allowed to look forward) ---
    df[TARGET_COL] = (close.shift(-horizon) / close - 1) * 100

    return df.dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (TIMESTAMP_COL, PRICE_COL, TARGET_COL)]
