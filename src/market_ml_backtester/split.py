"""Chronological train/validation/test split for time-series data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class DataSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> DataSplit:
    """Split df chronologically into train / validation / test sets.

    The DataFrame must already be sorted by date (ascending).
    Fractions must sum to <= 1.0; the remainder goes to test.

    No shuffling is performed — this preserves temporal order and prevents
    information leakage from future to past.
    """
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be less than 1.0")

    n = len(df)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    return DataSplit(train=train, val=val, test=test)
