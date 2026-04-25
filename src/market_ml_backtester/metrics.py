"""ML classification and trading backtest metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ml_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def compute_backtest_metrics(
    strategy_returns: pd.Series,
    buy_hold_returns: pd.Series,
    signals: pd.Series,
    trading_days_per_year: int = 252,
) -> dict[str, Any]:
    """Compute quantitative backtest metrics from daily return series.

    Args:
        strategy_returns: Daily returns of the strategy (after transaction costs).
        buy_hold_returns: Daily returns of buy-and-hold benchmark.
        signals: Binary signal series (1=long, 0=cash).
        trading_days_per_year: Used for annualisation.
    """
    equity = (1 + strategy_returns).cumprod()
    bh_equity = (1 + buy_hold_returns).cumprod()

    n = len(strategy_returns)
    total_return = float(equity.iloc[-1] - 1)
    bh_total_return = float(bh_equity.iloc[-1] - 1)

    mean_ret = strategy_returns.mean()
    std_ret = strategy_returns.std()
    sharpe = float((mean_ret / std_ret * np.sqrt(trading_days_per_year)) if std_ret > 0 else 0.0)

    max_drawdown = float(_compute_max_drawdown(equity))

    n_long = int((signals == 1).sum())
    trades = _count_trades(signals)
    winning_trades = int((strategy_returns[signals == 1] > 0).sum())
    win_rate = float(winning_trades / n_long) if n_long > 0 else 0.0
    avg_trade = float(strategy_returns[signals == 1].mean() if n_long > 0 else 0.0)

    annualized_return = float((1 + total_return) ** (trading_days_per_year / n) - 1)
    benchmark_delta = total_return - bh_total_return
    market_exposure = float(n_long / n) if n > 0 else 0.0
    signal_changes = int(signals.diff().fillna(0).abs().sum())

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "buy_and_hold_return": bh_total_return,
        "benchmark_delta": benchmark_delta,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "number_of_trades": trades,
        "signal_changes": signal_changes,
        "average_trade_return": avg_trade,
        "market_exposure": market_exposure,
        "test_period_days": n,
    }


def compute_label_diagnostics(
    bt_result: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    """Summarise label and return distribution in the test set.

    Args:
        bt_result: Output of run_backtest — must have columns true_label,
                   next_return, signal.
        threshold: Signal threshold used during backtesting.

    Returns:
        Dict with label rates and per-signal-group return averages.
    """
    n = len(bt_result)
    labels = bt_result["true_label"]
    returns = bt_result["next_return"]
    signals = bt_result["signal"]

    pos_rate = float((labels == 1).sum() / n) if n > 0 else 0.0
    long_mask = signals == 1
    cash_mask = signals == 0

    return {
        "test_rows": n,
        "positive_label_rate": pos_rate,
        "negative_label_rate": 1.0 - pos_rate,
        "avg_next_return": float(returns.mean()),
        "avg_next_return_signal_1": (
            float(returns[long_mask].mean()) if long_mask.any() else float("nan")
        ),
        "avg_next_return_signal_0": (
            float(returns[cash_mask].mean()) if cash_mask.any() else float("nan")
        ),
    }


def compute_model_diagnostics(
    probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Summarise predicted probability distribution.

    Args:
        probs: Array of predicted probabilities (one per test row).
        threshold: Signal threshold for long/cash decision.
    """
    return {
        "avg_predicted_prob": float(probs.mean()),
        "min_predicted_prob": float(probs.min()),
        "max_predicted_prob": float(probs.max()),
        "pct_above_threshold": float((probs > threshold).mean()),
    }


def _compute_max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum peak-to-trough decline in an equity curve."""
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max
    return float(drawdown.min())


def _count_trades(signals: pd.Series) -> int:
    """Count number of long entries (transitions from 0→1)."""
    transitions = signals.diff().fillna(signals.iloc[0])
    return int((transitions == 1).sum())
