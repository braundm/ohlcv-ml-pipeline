"""OHLCV data loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"date", "open", "high", "low", "close", "volume"}


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate an OHLCV CSV file.

    Returns a DataFrame indexed by date (DatetimeIndex), sorted ascending.
    Raises ValueError with a descriptive message on any validation failure.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns.str.lower())
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df.columns = df.columns.str.lower()

    try:
        df["date"] = pd.to_datetime(df["date"])
    except Exception as exc:
        raise ValueError(f"Cannot parse 'date' column: {exc}") from exc

    if df["date"].isna().any():
        raise ValueError("Some 'date' values could not be parsed.")

    if df["date"].duplicated().any():
        dupes = df["date"][df["date"].duplicated()].tolist()
        raise ValueError(f"Duplicate dates found: {dupes[:5]}")

    df = df.sort_values("date").reset_index(drop=True)
    df = df.set_index("date")

    for col in ("open", "high", "low", "close"):
        if (df[col] <= 0).any():
            raise ValueError(f"Non-positive values in '{col}' column.")

    if df["close"].isna().any():
        raise ValueError("NaN values found in 'close' column.")

    return df
