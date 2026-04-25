"""Tests for label generation — verify no data leakage and correct shift."""

import pandas as pd

from market_ml_backtester.labels import add_forward_return_labels


def _make_df(closes):
    n = len(closes)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame({"close": closes, "feature_x": range(n)}, index=dates)


def test_last_row_dropped():
    df = _make_df([100, 102, 101, 105, 103])
    labeled = add_forward_return_labels(df)
    assert len(labeled) == len(df) - 1


def test_next_return_is_correct_shift():
    closes = [100.0, 110.0, 105.0, 120.0, 115.0]
    df = _make_df(closes)
    labeled = add_forward_return_labels(df)
    # next_return at row 0 should be (110/100) - 1 = 0.10
    assert abs(labeled["next_return"].iloc[0] - 0.10) < 1e-10
    # next_return at row 1: (105/110) - 1
    assert abs(labeled["next_return"].iloc[1] - (105 / 110 - 1)) < 1e-10


def test_label_binary():
    df = _make_df([100, 200, 50, 100])
    labeled = add_forward_return_labels(df, threshold=0.001)
    assert set(labeled["label"].unique()).issubset({0, 1})


def test_label_uses_threshold():
    # threshold=0.05: only >5% moves get label=1
    closes = [100.0, 106.0, 103.0, 102.0]  # returns: +6%, -2.8%, -0.97%
    df = _make_df(closes)
    labeled = add_forward_return_labels(df, threshold=0.05)
    assert labeled["label"].iloc[0] == 1  # +6% > 5%
    assert labeled["label"].iloc[1] == 0  # -2.8% < 5%
    assert labeled["label"].iloc[2] == 0  # -0.97% < 5%


def test_no_future_close_in_features():
    """The feature columns must be identical before and after labeling."""
    closes = list(range(100, 150, 1))
    df = _make_df(closes)
    labeled = add_forward_return_labels(df)
    # feature_x column should be unchanged in the surviving rows
    surviving_idx = labeled.index
    assert (labeled["feature_x"] == df.loc[surviving_idx, "feature_x"]).all()
