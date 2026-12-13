
"""Data cleaning + feature engineering.

OWNER: Murli Mohan Sarika

clean_prices(prices):
    - Sort timestamps and remove duplicates.
    - Remove invalid OHLC candles.
    - Fill missing one-minute candles using the previous close.
    - Set volume to zero for inserted candles.
    - Store cleaning statistics in DataFrame attributes.

build_features(prices):
    - Build 12 features using current and past data only.
    - Calculate the future percentage-change target.
    - Remove rows containing NaN values.

feature_columns(df):
    - Return all feature columns, excluding timestamp, close and target.
"""

from __future__ import annotations

import pandas as pd

from dss.config import HORIZON_MIN, PRICE_COL, TARGET_COL, TIMESTAMP_COL


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Clean price data and fill missing one-minute candles."""

    # Step 1: Sort timestamps and remove duplicates
    df = prices.sort_values(TIMESTAMP_COL).drop_duplicates(
        subset=TIMESTAMP_COL,
        keep="last"
    ).copy()

    # Step 2: Remove invalid OHLC candles
    ohlc = ["open", "high", "low", "close"]

    valid_prices = (df[ohlc] > 0).all(axis=1)

    valid_candles = (
        (df["high"] >= df["low"])
        & (df["high"] >= df[["open", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "close"]].min(axis=1))
    )

    invalid_candles_removed = int(
        (~(valid_prices & valid_candles)).sum()
    )

    df = df[valid_prices & valid_candles].copy()

    # Handle the case where no valid candles remain
    if df.empty:
        result = df.reset_index(drop=True)
        result.attrs["filled_minutes"] = 0
        result.attrs["invalid_candles_removed"] = invalid_candles_removed
        return result

    # Step 3: Create a complete one-minute timestamp grid
    df = df.set_index(TIMESTAMP_COL)

    full_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="1min",
        tz=df.index.tz
    )

    # Count missing minutes
    filled_minutes = len(full_index) - len(df)

    # Add missing timestamps
    df = df.reindex(full_index)
    df.index.name = TIMESTAMP_COL

    # Step 4: Fill missing candles using the previous closing price
    missing = df["close"].isna()
    previous_close = df["close"].ffill()

    for col in ["open", "high", "low", "close"]:
        df.loc[missing, col] = previous_close[missing]

    # No trading activity during inserted minutes
    df.loc[missing, "volume"] = 0

    # Step 5: Return cleaned data and store cleaning statistics
    result = df.reset_index()

    result.attrs["filled_minutes"] = filled_minutes
    result.attrs["invalid_candles_removed"] = invalid_candles_removed

    return result


def build_features(
    prices: pd.DataFrame,
    horizon: int = HORIZON_MIN
) -> pd.DataFrame:
    """Build 12 features and the future percentage-change target."""

    # Keep timestamp and close in the output.
    # Volume is used for calculations but is not an independent feature.
    df = prices[[TIMESTAMP_COL, PRICE_COL]].copy()

    close = df[PRICE_COL]
    volume = prices["volume"]

    # --------------------------------------------------
    # 1. Lagged returns
    # --------------------------------------------------

    df["ret_1"] = close.pct_change(1, fill_method=None) * 100
    df["ret_5"] = close.pct_change(5, fill_method=None) * 100
    df["ret_15"] = close.pct_change(15, fill_method=None) * 100
    df["ret_60"] = close.pct_change(60, fill_method=None) * 100

    # --------------------------------------------------
    # 2. Moving-average gaps
    # --------------------------------------------------

    ma_5 = close.rolling(window=5).mean()
    ma_15 = close.rolling(window=15).mean()
    ma_60 = close.rolling(window=60).mean()

    df["ma_gap_5"] = (close / ma_5 - 1) * 100
    df["ma_gap_15"] = (close / ma_15 - 1) * 100
    df["ma_gap_60"] = (close / ma_60 - 1) * 100

    # --------------------------------------------------
    # 3. Rolling volatility
    # --------------------------------------------------

    df["volatility_15"] = df["ret_1"].rolling(window=15).std()
    df["volatility_60"] = df["ret_1"].rolling(window=60).std()

    # --------------------------------------------------
    # 4. Relative Strength Index (RSI)
    # --------------------------------------------------

    price_change = close.diff()

    gains = price_change.clip(lower=0)
    losses = -price_change.clip(upper=0)

    average_gain = gains.rolling(window=14).mean()
    average_loss = losses.rolling(window=14).mean()

    relative_strength = average_gain / average_loss

    rsi = 100 - (100 / (1 + relative_strength))

    # Handle periods with no losses or no price movement
    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0), 100
    )
    rsi = rsi.mask(
        (average_loss == 0) & (average_gain == 0), 50
    )

    df["rsi_14"] = rsi

    # --------------------------------------------------
    # 5. Volume change
    # --------------------------------------------------

    average_volume_60 = volume.rolling(window=60).mean()

    df["volume_change"] = (
        volume / average_volume_60
    ).where(average_volume_60 > 0, 0)

    # --------------------------------------------------
    # 6. Hour of day (UTC)
    # --------------------------------------------------

    df["hour"] = pd.to_datetime(
        df[TIMESTAMP_COL]
    ).dt.hour

    # --------------------------------------------------
    # Target: future percentage change
    # --------------------------------------------------

    df[TARGET_COL] = (
        (close.shift(-horizon) / close - 1) * 100
    )

    # Remove rows with NaN values from calculations
    return df.dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return feature names, excluding timestamp, close and target."""

    return [
        col for col in df.columns
        if col not in (TIMESTAMP_COL, PRICE_COL, TARGET_COL)
    ]
