"""Forward-return label generation without data leakage.

The label at time t is based on the return from close[t] to close[t+1].
This is safe: during training the model only sees features up to time t,
and the label represents what happens the *next* day.
"""

from __future__ import annotations

import pandas as pd


def add_forward_return_labels(
    df: pd.DataFrame,
    threshold: float = 0.001,
) -> pd.DataFrame:
    """Attach next-day return and binary label columns to a feature DataFrame.

    Args:
        df: DataFrame with at least a 'close' column (from build_features output
            joined with the original OHLCV, or the features frame aligned to
            the OHLCV index).
        threshold: Minimum next-day return to produce label=1. Represents the
            transaction cost hurdle: only predict positive when expected return
            exceeds the round-trip cost.

    Returns:
        Copy of df with two new columns:
            next_return  — float, close[t+1]/close[t] - 1
            label        — int (0 or 1)
        The last row (for which no next-day return exists) is dropped.
    """
    out = df.copy()
    out["next_return"] = out["close"].shift(-1) / out["close"] - 1
    out["label"] = (out["next_return"] > threshold).astype(int)
    # Drop last row: next_return is NaN there (no future close available)
    out = out.dropna(subset=["next_return"])
    return out
