"""Simple long/cash backtest engine with transaction costs."""

from __future__ import annotations

import pandas as pd


def run_backtest(
    predictions: pd.DataFrame,
    threshold: float = 0.55,
    transaction_cost: float = 0.001,
) -> pd.DataFrame:
    """Apply trading signals and compute strategy returns.

    Args:
        predictions: DataFrame with columns: close, next_return, true_label,
                     predicted_probability. Must be sorted by date ascending.
        threshold: Probability threshold above which signal=1 (long).
        transaction_cost: One-way cost applied on each position change.

    Returns:
        predictions DataFrame extended with:
            signal             — 1 (long) or 0 (cash)
            strategy_return    — daily return after transaction costs
            equity             — cumulative equity curve (starts at 1.0)
            buy_hold_equity    — buy-and-hold equity curve for comparison
    """
    df = predictions.copy()

    df["signal"] = (df["predicted_probability"] > threshold).astype(int)

    # Detect position changes to apply transaction cost
    prev_signal = df["signal"].shift(1).fillna(0)
    position_changed = (df["signal"] != prev_signal).astype(int)

    # Strategy return: if long, earn next_return; if cash, earn 0
    raw_return = df["signal"] * df["next_return"]
    cost = position_changed * transaction_cost
    df["strategy_return"] = raw_return - cost

    df["equity"] = (1 + df["strategy_return"]).cumprod()
    df["buy_hold_equity"] = (1 + df["next_return"]).cumprod()

    return df
