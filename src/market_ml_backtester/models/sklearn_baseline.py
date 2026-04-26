"""Scikit-learn baseline classifiers.

Provides a common interface matching the torch_mlp trainer so both models
can be swapped in the CLI without special-casing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "high_low_range_pct",
    "close_open_pct",
    "volume_change_1d",
    "volume_zscore_20d",
    "ma_ratio_5_20",
    "momentum_10d",
]


class SklearnModel:
    """Wrapper around a scikit-learn classifier with a standard fit/predict API."""

    def __init__(self, model_name: str = "logistic") -> None:
        if model_name == "logistic":
            self.clf = LogisticRegression(max_iter=1000, random_state=42)
        elif model_name == "random_forest":
            self.clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        else:
            raise ValueError(f"Unknown model_name: {model_name!r}")
        self.scaler = StandardScaler()
        self.model_name = model_name

    def _extract(self, df: pd.DataFrame) -> np.ndarray:
        available = [c for c in FEATURE_COLS if c in df.columns]
        return df[available].values

    def fit(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        include_val: bool = True,
    ) -> SklearnModel:
        """Fit on train, optionally adding validation rows for legacy single-split runs."""
        combined = pd.concat([train, val]) if include_val else train
        X = self._extract(combined)
        y = combined["label"].values
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return probability of label=1 for each row in df."""
        X = self._extract(df)
        X_scaled = self.scaler.transform(X)
        return self.clf.predict_proba(X_scaled)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(df)
        return (proba > 0.5).astype(int)
