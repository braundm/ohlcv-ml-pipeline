"""Portfolio-level signal application and metrics for multi-ticker backtests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from market_ml_backtester.metrics import _compute_max_drawdown


def apply_portfolio_signals(
    predictions: pd.DataFrame,
    threshold: float,
    transaction_cost: float,
    probability_col: str = "predicted_probability",
) -> pd.DataFrame:
    """Apply long/cash signals per ticker and aggregate equal-weight daily returns."""
    required = {"ticker", "next_return", probability_col}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing required prediction columns: {sorted(missing)}")

    df = predictions.copy().sort_values(["ticker"], kind="stable").sort_index(kind="stable")
    df["signal"] = (df[probability_col] > threshold).astype(int)
    prev_signal = df.groupby("ticker")["signal"].shift(1).fillna(0)
    df["position_changed"] = (df["signal"] != prev_signal).astype(int)
    df["strategy_return"] = df["signal"] * df["next_return"] - (
        df["position_changed"] * transaction_cost
    )
    df["buy_hold_return"] = df["next_return"]

    daily = (
        df.groupby(df.index)
        .agg(
            strategy_return=("strategy_return", "mean"),
            buy_hold_return=("buy_hold_return", "mean"),
            market_exposure=("signal", "mean"),
            active_tickers=("ticker", "nunique"),
            signal_changes=("position_changed", "sum"),
        )
        .sort_index()
    )
    daily["equity"] = (1 + daily["strategy_return"]).cumprod()
    daily["buy_hold_equity"] = (1 + daily["buy_hold_return"]).cumprod()

    return df.join(
        daily[
            [
                "equity",
                "buy_hold_equity",
                "market_exposure",
                "active_tickers",
                "signal_changes",
            ]
        ],
        how="left",
        rsuffix="_portfolio",
    )


def compute_portfolio_metrics(
    result: pd.DataFrame,
    trading_days_per_year: int = 252,
) -> dict[str, Any]:
    """Compute metrics from an output frame produced by `apply_portfolio_signals`."""
    daily = _daily_from_predictions(result)
    n = len(daily)
    if n == 0:
        raise ValueError("Cannot compute portfolio metrics for an empty result.")

    equity = daily["equity"]
    bh_equity = daily["buy_hold_equity"]
    total_return = float(equity.iloc[-1] - 1)
    bh_return = float(bh_equity.iloc[-1] - 1)

    std_ret = daily["strategy_return"].std()
    mean_ret = daily["strategy_return"].mean()
    sharpe = float((mean_ret / std_ret * np.sqrt(trading_days_per_year)) if std_ret > 0 else 0.0)
    annualized = float((1 + total_return) ** (trading_days_per_year / n) - 1)
    signal_changes = int(result["position_changed"].sum())
    long_rows = result["signal"] == 1

    return {
        "total_return": total_return,
        "annualized_return": annualized,
        "buy_and_hold_return": bh_return,
        "benchmark_delta": total_return - bh_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(_compute_max_drawdown(equity)),
        "win_rate": float((result.loc[long_rows, "strategy_return"] > 0).mean())
        if long_rows.any()
        else 0.0,
        "number_of_trades": signal_changes,
        "signal_changes": signal_changes,
        "average_trade_return": float(result.loc[long_rows, "strategy_return"].mean())
        if long_rows.any()
        else 0.0,
        "market_exposure": float(daily["market_exposure"].mean()),
        "test_period_days": n,
        "avg_active_tickers": float(daily["active_tickers"].mean()),
    }


def portfolio_equity_curve(result: pd.DataFrame) -> pd.DataFrame:
    """Return one daily row with strategy and benchmark equity curves."""
    daily = _daily_from_predictions(result)
    return daily[
        [
            "strategy_return",
            "buy_hold_return",
            "equity",
            "buy_hold_equity",
            "market_exposure",
            "active_tickers",
        ]
    ].copy()


def monthly_returns(equity_curve: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly strategy and buy-and-hold returns from daily returns."""
    monthly = (
        equity_curve[["strategy_return", "buy_hold_return"]]
        .resample("ME")
        .apply(lambda s: (1 + s).prod() - 1)
    )
    monthly.index = monthly.index.strftime("%Y-%m")
    return monthly


def drawdown_curve(equity_curve: pd.DataFrame) -> pd.DataFrame:
    """Return strategy and benchmark drawdown curves."""
    out = pd.DataFrame(index=equity_curve.index)
    out["strategy_drawdown"] = (
        equity_curve["equity"] - equity_curve["equity"].cummax()
    ) / equity_curve["equity"].cummax()
    out["buy_hold_drawdown"] = (
        equity_curve["buy_hold_equity"] - equity_curve["buy_hold_equity"].cummax()
    ) / equity_curve["buy_hold_equity"].cummax()
    return out


def _daily_from_predictions(result: pd.DataFrame) -> pd.DataFrame:
    daily = (
        result.groupby(result.index)
        .agg(
            strategy_return=("strategy_return", "mean"),
            buy_hold_return=("buy_hold_return", "mean"),
            equity=("equity", "first"),
            buy_hold_equity=("buy_hold_equity", "first"),
            market_exposure=("signal", "mean"),
            active_tickers=("ticker", "nunique"),
        )
        .sort_index()
    )
    return daily
