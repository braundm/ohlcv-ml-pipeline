"""Feature engineering from raw OHLCV data.

All features are computed using only past and present data — no look-ahead.
"""

from __future__ import annotations

import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical features from an OHLCV DataFrame.

    Input DataFrame must have columns: open, high, low, close, volume.
    Returns a new DataFrame with feature columns appended.
    Rows with NaN features (warm-up period) are dropped.
    """
    f = pd.DataFrame(index=df.index)

    close = df["close"]
    volume = df["volume"]

    # Return features
    f["return_1d"] = close.pct_change(1)
    f["return_3d"] = close.pct_change(3)
    f["return_5d"] = close.pct_change(5)
    f["return_10d"] = close.pct_change(10)
    f["return_20d"] = close.pct_change(20)

    # Volatility (rolling std of daily returns)
    daily_ret = close.pct_change(1)
    f["volatility_5d"] = daily_ret.rolling(5).std()
    f["volatility_10d"] = daily_ret.rolling(10).std()
    f["volatility_20d"] = daily_ret.rolling(20).std()

    # Intraday range features — use only current-day OHLC
    f["high_low_range_pct"] = (df["high"] - df["low"]) / df["close"]
    f["close_open_pct"] = (df["close"] - df["open"]) / df["open"]

    # Volume features
    f["volume_change_1d"] = volume.pct_change(1)
    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()
    f["volume_zscore_20d"] = (volume - vol_mean) / vol_std

    # Moving average ratio
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    f["ma_ratio_5_20"] = ma5 / ma20

    # Momentum
    f["momentum_10d"] = close / close.shift(10) - 1

    # Drop warm-up rows where any feature is NaN
    f = f.dropna()

    return f
