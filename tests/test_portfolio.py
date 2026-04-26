"""Tests for multi-ticker portfolio backtesting."""

from __future__ import annotations

import pandas as pd

from market_ml_backtester.portfolio import (
    apply_portfolio_signals,
    compute_portfolio_metrics,
    portfolio_equity_curve,
)


def _make_predictions() -> pd.DataFrame:
    dates = pd.to_datetime(["2023-01-02", "2023-01-02", "2023-01-03", "2023-01-03"])
    return pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "AAA", "BBB"],
            "next_return": [0.01, -0.01, 0.02, 0.01],
            "predicted_probability": [0.8, 0.2, 0.7, 0.9],
            "true_label": [1, 0, 1, 1],
        },
        index=dates,
    )


def test_apply_portfolio_signals_equal_weights_daily_returns():
    result = apply_portfolio_signals(_make_predictions(), threshold=0.5, transaction_cost=0.0)
    curve = portfolio_equity_curve(result)

    assert curve["strategy_return"].iloc[0] == 0.005
    assert curve["strategy_return"].iloc[1] == 0.015
    assert curve["market_exposure"].iloc[0] == 0.5
    assert curve["market_exposure"].iloc[1] == 1.0


def test_compute_portfolio_metrics_keys():
    result = apply_portfolio_signals(_make_predictions(), threshold=0.5, transaction_cost=0.001)
    metrics = compute_portfolio_metrics(result)

    for key in (
        "total_return",
        "buy_and_hold_return",
        "benchmark_delta",
        "sharpe_ratio",
        "max_drawdown",
        "market_exposure",
        "avg_active_tickers",
    ):
        assert key in metrics
