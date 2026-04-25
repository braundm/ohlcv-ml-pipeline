"""Tests for feature engineering — critical: no look-ahead."""

import numpy as np
import pandas as pd

from market_ml_backtester.features import build_features


def test_returns_feature_columns(sample_ohlcv):
    f = build_features(sample_ohlcv)
    expected = {
        "return_1d",
        "return_5d",
        "return_10d",
        "return_20d",
        "volatility_5d",
        "volatility_20d",
        "high_low_range_pct",
        "close_open_pct",
        "volume_change_1d",
        "volume_zscore_20d",
        "ma_ratio_5_20",
        "momentum_10d",
    }
    assert expected.issubset(set(f.columns))


def test_no_nan_after_build(sample_ohlcv):
    f = build_features(sample_ohlcv)
    assert not f.isna().any().any(), "Features contain NaN values after warm-up drop"


def test_feature_index_subset_of_input(sample_ohlcv):
    f = build_features(sample_ohlcv)
    assert f.index.isin(sample_ohlcv.index).all()


def test_no_future_leakage(sample_ohlcv):
    """Features at row t must not change when future rows are removed."""
    f_full = build_features(sample_ohlcv)
    # Compute features on data truncated at the 30th row
    truncated = sample_ohlcv.iloc[:30]
    f_trunc = build_features(truncated)

    common_idx = f_full.index.intersection(f_trunc.index)
    assert len(common_idx) > 0

    for col in f_trunc.columns:
        diff = (f_full.loc[common_idx, col] - f_trunc.loc[common_idx, col]).abs()
        assert diff.max() < 1e-10, (
            f"Feature '{col}' differs when future data is removed — possible look-ahead!"
        )


def test_warm_up_rows_dropped(sample_ohlcv):
    # The slowest-building feature needs 20 days; output must be shorter
    f = build_features(sample_ohlcv)
    assert len(f) < len(sample_ohlcv)


def test_ma_ratio_near_one_for_trending_data():
    # Flat close → MA5 == MA20 → ratio == 1.
    # Volume has small variation so volume_zscore_20d doesn't divide by zero.
    n = 50
    np.random.seed(0)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    volume = 1_000_000 + np.random.randint(-10_000, 10_000, n)
    df = pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": volume.astype(float),
        },
        index=dates,
    )
    f = build_features(df)
    assert len(f) > 0, "No rows survived warm-up — increase n"
    assert (f["ma_ratio_5_20"] - 1.0).abs().max() < 1e-10
