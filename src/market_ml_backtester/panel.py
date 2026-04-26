"""Build a multi-ticker feature panel from OHLCV CSV files."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from market_ml_backtester.data import load_ohlcv_csv
from market_ml_backtester.features import build_features
from market_ml_backtester.labels import add_forward_return_labels


def build_panel_dataset(
    csv_paths: Iterable[str | Path],
    transaction_cost: float = 0.001,
    min_rows_per_ticker: int = 252,
) -> pd.DataFrame:
    """Build a leakage-safe panel dataset from one OHLCV CSV per ticker.

    The returned DataFrame is indexed by date and contains a `ticker` column.
    Each ticker is feature-engineered independently, so rolling statistics never
    cross instruments.
    """
    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        raw = load_ohlcv_csv(path)
        ticker = _infer_ticker(raw, Path(path))
        if len(raw) < min_rows_per_ticker:
            continue

        features = build_features(raw)
        labeled = add_forward_return_labels(
            features.join(raw[["close"]], how="left"),
            threshold=transaction_cost,
        )
        if len(labeled) < min_rows_per_ticker:
            continue

        labeled = labeled.copy()
        labeled["ticker"] = ticker
        frames.append(labeled)

    if not frames:
        raise ValueError("No ticker had enough rows to build a panel dataset.")

    panel = pd.concat(frames).sort_index()
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
    return panel


def list_csv_files(input_dir: str | Path) -> list[Path]:
    """Return CSV files under a market-data directory."""
    return sorted(Path(input_dir).glob("*.csv"))


def _infer_ticker(raw: pd.DataFrame, path: Path) -> str:
    if "ticker" in raw.columns and raw["ticker"].notna().any():
        return str(raw["ticker"].dropna().iloc[0])
    return path.stem.replace("_", ".")
