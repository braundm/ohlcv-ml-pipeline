"""Tests for chronological data split."""

import numpy as np
import pandas as pd
import pytest

from market_ml_backtester.split import chronological_train_val_test_split


def _make_df(n=100):
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    return pd.DataFrame({"close": np.arange(n, dtype=float)}, index=dates)


def test_split_sizes():
    df = _make_df(100)
    s = chronological_train_val_test_split(df, train_frac=0.70, val_frac=0.15)
    assert len(s.train) == 70
    assert len(s.val) == 15
    assert len(s.test) == 15


def test_no_date_overlap():
    df = _make_df(100)
    s = chronological_train_val_test_split(df)
    train_dates = set(s.train.index)
    val_dates = set(s.val.index)
    test_dates = set(s.test.index)
    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)


def test_temporal_ordering():
    """All train dates must precede all val dates; all val dates precede test dates."""
    df = _make_df(100)
    s = chronological_train_val_test_split(df)
    assert s.train.index.max() < s.val.index.min()
    assert s.val.index.max() < s.test.index.min()


def test_covers_all_rows():
    df = _make_df(100)
    s = chronological_train_val_test_split(df)
    assert len(s.train) + len(s.val) + len(s.test) == len(df)


def test_invalid_fracs_raises():
    df = _make_df(100)
    with pytest.raises(ValueError):
        chronological_train_val_test_split(df, train_frac=0.85, val_frac=0.15)
