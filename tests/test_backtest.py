"""Tests for the backtest engine."""

import pandas as pd
import pytest

from market_ml_backtester.backtest import run_backtest


def _make_predictions(n=10, prob=0.6, next_ret=0.005):
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "close": [100.0] * n,
            "next_return": [next_ret] * n,
            "true_label": [1] * n,
            "predicted_probability": [prob] * n,
        },
        index=dates,
    )


def test_signal_above_threshold_is_long():
    df = _make_predictions(prob=0.7)
    result = run_backtest(df, threshold=0.55, transaction_cost=0.0)
    assert (result["signal"] == 1).all()


def test_signal_below_threshold_is_cash():
    df = _make_predictions(prob=0.4)
    result = run_backtest(df, threshold=0.55, transaction_cost=0.0)
    assert (result["signal"] == 0).all()


def test_cash_signal_earns_zero_return():
    df = _make_predictions(prob=0.3, next_ret=0.01)
    result = run_backtest(df, threshold=0.55, transaction_cost=0.0)
    assert (result["strategy_return"] == 0.0).all()


def test_transaction_cost_deducted():
    """On position change, cost must reduce strategy return."""
    # prob alternates → signal changes every row
    n = 6
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    probs = [0.6, 0.4, 0.6, 0.4, 0.6, 0.4]
    df = pd.DataFrame(
        {
            "close": [100.0] * n,
            "next_return": [0.01] * n,
            "true_label": [1] * n,
            "predicted_probability": probs,
        },
        index=dates,
    )
    result_no_cost = run_backtest(df, threshold=0.55, transaction_cost=0.0)
    result_with_cost = run_backtest(df, threshold=0.55, transaction_cost=0.001)

    # Where signal==1, return with cost must be <= return without cost
    long_rows = result_with_cost["signal"] == 1
    assert (
        result_with_cost.loc[long_rows, "strategy_return"]
        <= result_no_cost.loc[long_rows, "strategy_return"]
    ).all()


def test_equity_starts_at_first_period_value():
    df = _make_predictions(prob=0.6, next_ret=0.01)
    result = run_backtest(df, threshold=0.55, transaction_cost=0.0)
    # First equity value = 1 + first strategy_return
    expected_first = 1 + result["strategy_return"].iloc[0]
    assert result["equity"].iloc[0] == pytest.approx(expected_first, rel=1e-6)


def test_output_columns():
    df = _make_predictions()
    result = run_backtest(df)
    for col in ("signal", "strategy_return", "equity", "buy_hold_equity"):
        assert col in result.columns


def test_buy_hold_equity_ignores_signal():
    """buy_hold_equity must equal cumulative product of next_return regardless of signal."""
    df = _make_predictions(prob=0.3, next_ret=0.005)  # all signals=0
    result = run_backtest(df, threshold=0.55, transaction_cost=0.0)
    expected_bh = (1 + df["next_return"]).cumprod()
    pd.testing.assert_series_equal(
        result["buy_hold_equity"].reset_index(drop=True),
        expected_bh.reset_index(drop=True),
        check_names=False,
    )
