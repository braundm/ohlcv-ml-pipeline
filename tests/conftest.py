"""Shared test fixtures."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """50 days of synthetic OHLCV data with a DatetimeIndex."""
    np.random.seed(42)
    n = 50
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    close = 100 * np.cumprod(1 + np.random.normal(0.0005, 0.01, n))
    open_ = close * (1 + np.random.normal(0, 0.003, n))
    high = np.maximum(close, open_) * (1 + np.abs(np.random.normal(0, 0.003, n)))
    low = np.minimum(close, open_) * (1 - np.abs(np.random.normal(0, 0.003, n)))
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
    df.index.name = "date"
    return df
