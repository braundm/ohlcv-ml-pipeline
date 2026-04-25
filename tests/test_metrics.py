"""Tests for ML and backtest metric computations."""

import math

import numpy as np
import pandas as pd
import pytest

from market_ml_backtester.metrics import (
    _compute_max_drawdown,
    compute_backtest_metrics,
    compute_label_diagnostics,
    compute_ml_metrics,
    compute_model_diagnostics,
)

# --- ML metrics ---


def test_perfect_classifier():
    y = np.array([0, 1, 1, 0, 1])
    m = compute_ml_metrics(y, y, y.astype(float))
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0


def test_ml_metrics_keys():
    y = np.array([0, 1, 0, 1])
    p = np.array([0, 1, 1, 0])
    prob = np.array([0.1, 0.9, 0.8, 0.2])
    m = compute_ml_metrics(y, p, prob)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"):
        assert key in m


def test_confusion_matrix_shape():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 0, 1])
    m = compute_ml_metrics(y, p, np.array([0.1, 0.9, 0.2, 0.8]))
    cm = m["confusion_matrix"]
    assert len(cm) == 2 and len(cm[0]) == 2


# --- Max drawdown ---


def test_max_drawdown_no_drawdown():
    equity = pd.Series([1.0, 1.05, 1.10, 1.15])
    dd = _compute_max_drawdown(equity)
    assert dd == pytest.approx(0.0, abs=1e-10)


def test_max_drawdown_known_value():
    # Peak = 1.10, trough = 0.99 → drawdown = (0.99 - 1.10) / 1.10
    equity = pd.Series([1.0, 1.10, 0.99, 1.05])
    dd = _compute_max_drawdown(equity)
    expected = (0.99 - 1.10) / 1.10
    assert dd == pytest.approx(expected, rel=1e-6)


def test_max_drawdown_is_non_positive():
    equity = pd.Series([1.0, 1.2, 0.8, 1.1])
    assert _compute_max_drawdown(equity) <= 0.0


# --- Backtest metrics ---


def _make_bt_inputs(n=20):
    np.random.seed(0)
    strategy_returns = pd.Series(np.random.normal(0.001, 0.01, n))
    buy_hold_returns = pd.Series(np.random.normal(0.0005, 0.01, n))
    signals = pd.Series([i % 2 for i in range(n)])
    return strategy_returns, buy_hold_returns, signals


def test_backtest_metrics_keys():
    sr, bhr, sig = _make_bt_inputs()
    m = compute_backtest_metrics(sr, bhr, sig)
    for key in (
        "total_return",
        "annualized_return",
        "buy_and_hold_return",
        "benchmark_delta",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
        "number_of_trades",
        "signal_changes",
        "average_trade_return",
        "market_exposure",
        "test_period_days",
    ):
        assert key in m, f"Missing key: {key}"


def test_benchmark_delta_is_difference():
    sr, bhr, sig = _make_bt_inputs()
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["benchmark_delta"] == pytest.approx(
        m["total_return"] - m["buy_and_hold_return"], rel=1e-9
    )


def test_benchmark_delta_sign_positive():
    # Strategy clearly beats B&H
    sr = pd.Series([0.01] * 20)
    bhr = pd.Series([0.001] * 20)
    sig = pd.Series([1] * 20)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["benchmark_delta"] > 0


def test_benchmark_delta_sign_negative():
    # Strategy clearly loses to B&H
    sr = pd.Series([0.001] * 20)
    bhr = pd.Series([0.01] * 20)
    sig = pd.Series([1] * 20)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["benchmark_delta"] < 0


def test_market_exposure_all_long():
    sr = pd.Series([0.001] * 10)
    bhr = pd.Series([0.001] * 10)
    sig = pd.Series([1] * 10)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["market_exposure"] == pytest.approx(1.0)


def test_market_exposure_all_cash():
    sr = pd.Series([0.0] * 10)
    bhr = pd.Series([0.001] * 10)
    sig = pd.Series([0] * 10)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["market_exposure"] == pytest.approx(0.0)


def test_market_exposure_half():
    sr = pd.Series([0.001] * 10)
    bhr = pd.Series([0.001] * 10)
    sig = pd.Series([1, 0] * 5)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["market_exposure"] == pytest.approx(0.5)


def test_signal_changes_counted():
    # 0→1→0→1 = 3 changes
    sr = pd.Series([0.0] * 4)
    bhr = pd.Series([0.0] * 4)
    sig = pd.Series([0, 1, 0, 1])
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["signal_changes"] == 3


def test_test_period_days():
    sr, bhr, sig = _make_bt_inputs(n=30)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["test_period_days"] == 30


def test_win_rate_bounds():
    sr, bhr, sig = _make_bt_inputs()
    m = compute_backtest_metrics(sr, bhr, sig)
    assert 0.0 <= m["win_rate"] <= 1.0


def test_backtest_subtracts_costs():
    n = 10
    sr = pd.Series([-0.001] * n)
    bhr = pd.Series([0.0] * n)
    sig = pd.Series([1] * n)
    m = compute_backtest_metrics(sr, bhr, sig)
    assert m["total_return"] < 0.0


# --- Label diagnostics ---


def _make_bt_result(n=20, pos_rate=0.6, threshold=0.55):
    np.random.seed(1)
    n_pos = int(n * pos_rate)
    labels = np.array([1] * n_pos + [0] * (n - n_pos))
    next_ret = np.random.normal(0.002, 0.01, n)
    probs = np.random.uniform(0.4, 0.7, n)
    signals = (probs > threshold).astype(int)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "true_label": labels,
            "next_return": next_ret,
            "signal": signals,
            "predicted_probability": probs,
        },
        index=dates,
    )


def test_label_diag_keys():
    df = _make_bt_result()
    d = compute_label_diagnostics(df, threshold=0.55)
    for key in (
        "test_rows",
        "positive_label_rate",
        "negative_label_rate",
        "avg_next_return",
        "avg_next_return_signal_1",
        "avg_next_return_signal_0",
    ):
        assert key in d, f"Missing key: {key}"


def test_positive_label_rate_correct():
    df = _make_bt_result(n=10, pos_rate=0.7)
    d = compute_label_diagnostics(df, threshold=0.55)
    assert d["positive_label_rate"] == pytest.approx(0.7)
    assert d["negative_label_rate"] == pytest.approx(0.3)


def test_label_rates_sum_to_one():
    df = _make_bt_result(n=20, pos_rate=0.4)
    d = compute_label_diagnostics(df, threshold=0.55)
    assert d["positive_label_rate"] + d["negative_label_rate"] == pytest.approx(1.0)


def test_label_diag_test_rows():
    df = _make_bt_result(n=15)
    d = compute_label_diagnostics(df, threshold=0.55)
    assert d["test_rows"] == 15


def test_avg_next_return_all_long():
    # All signals = 1 → avg_signal_0 is nan
    n = 10
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "true_label": [1] * n,
            "next_return": [0.01] * n,
            "signal": [1] * n,
            "predicted_probability": [0.8] * n,
        },
        index=dates,
    )
    d = compute_label_diagnostics(df, threshold=0.55)
    assert math.isnan(d["avg_next_return_signal_0"])
    assert d["avg_next_return_signal_1"] == pytest.approx(0.01)


# --- Model diagnostics ---


def test_model_diag_keys():
    probs = np.array([0.4, 0.5, 0.6, 0.7])
    d = compute_model_diagnostics(probs, threshold=0.55)
    for key in (
        "avg_predicted_prob",
        "min_predicted_prob",
        "max_predicted_prob",
        "pct_above_threshold",
    ):
        assert key in d


def test_pct_above_threshold():
    probs = np.array([0.4, 0.5, 0.6, 0.7])  # 2 of 4 > 0.55
    d = compute_model_diagnostics(probs, threshold=0.55)
    assert d["pct_above_threshold"] == pytest.approx(0.5)


def test_min_max_prob():
    probs = np.array([0.3, 0.5, 0.8])
    d = compute_model_diagnostics(probs, threshold=0.55)
    assert d["min_predicted_prob"] == pytest.approx(0.3)
    assert d["max_predicted_prob"] == pytest.approx(0.8)


def test_avg_prob():
    probs = np.array([0.4, 0.6])
    d = compute_model_diagnostics(probs, threshold=0.55)
    assert d["avg_predicted_prob"] == pytest.approx(0.5)
