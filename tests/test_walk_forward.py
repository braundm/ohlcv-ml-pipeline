"""Tests for walk-forward validation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from market_ml_backtester.models.torch_mlp import FEATURE_COLS
from market_ml_backtester.walk_forward import build_yearly_folds, tune_threshold


def _make_panel() -> pd.DataFrame:
    rows = []
    for year in range(2010, 2019):
        for ticker in ("AAA", "BBB"):
            for month in range(1, 4):
                rows.append(
                    {
                        "date": pd.Timestamp(year=year, month=month, day=1),
                        "ticker": ticker,
                        "close": 100.0,
                        "next_return": 0.01,
                        "label": 1,
                        "true_label": 1,
                        "predicted_probability": 0.8,
                    }
                    | {feature: 0.1 for feature in FEATURE_COLS}
                )
    return pd.DataFrame(rows).set_index("date")


def test_build_yearly_folds_expanding_windows():
    panel = _make_panel()
    folds = build_yearly_folds(panel, min_train_years=4, max_folds=2)

    assert len(folds) == 2
    assert folds[0].train_start == 2010
    assert folds[0].train_end == 2013
    assert folds[0].val_year == 2014
    assert folds[0].test_year == 2015
    assert folds[1].train_end == 2014


def test_tune_threshold_uses_validation_predictions():
    panel = _make_panel()
    panel["predicted_probability"] = np.linspace(0.4, 0.8, len(panel))
    threshold, metrics = tune_threshold(
        panel,
        thresholds=(0.45, 0.55, 0.65),
        transaction_cost=0.0,
        optimize_metric="total_return",
    )

    assert threshold in {0.45, 0.55, 0.65}
    assert "total_return" in metrics
