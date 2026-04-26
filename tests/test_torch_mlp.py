"""Tests for the v1 PyTorch tabular model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from market_ml_backtester.models.torch_mlp import FEATURE_COLS, TorchMLPModel


def _make_training_frame(n: int = 72) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    data = rng.normal(0.0, 1.0, size=(n, len(FEATURE_COLS)))
    df = pd.DataFrame(data, columns=FEATURE_COLS, index=dates)
    score = 1.2 * df["return_1d"] - 0.8 * df["volatility_5d"] + 0.5 * df["momentum_10d"]
    df["label"] = (score > score.median()).astype(int)
    return df


def test_torch_mlp_fit_predict_and_summary():
    df = _make_training_frame()
    model = TorchMLPModel(
        hidden_dims=(16, 8),
        epochs=5,
        patience=3,
        batch_size=16,
        device="cpu",
        use_amp=False,
        seed=123,
    )

    model.fit(df.iloc[:48], df.iloc[48:60])
    probs = model.predict_proba(df.iloc[60:])
    summary = model.get_training_summary()

    assert probs.shape == (12,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert summary["model_family"] == "residual_torch_mlp"
    assert summary["epochs_run"] >= 1
    assert summary["best_epoch"] >= 1
    assert len(model.training_history) == summary["epochs_run"]


def test_torch_mlp_save_artifact(tmp_path):
    df = _make_training_frame()
    model = TorchMLPModel(
        hidden_dims=(12, 8),
        epochs=3,
        patience=2,
        batch_size=12,
        device="cpu",
        use_amp=False,
        seed=7,
    ).fit(df.iloc[:48], df.iloc[48:60])

    path = tmp_path / "torch_model.pt"
    model.save_artifact(path)
    artifact = torch.load(path, map_location="cpu")

    assert path.exists()
    assert artifact["artifact_version"] == "1.0"
    assert artifact["config"]["hidden_dims"] == [12, 8]
    assert artifact["feature_cols"] == FEATURE_COLS
    assert "state_dict" in artifact
    assert "scaler" in artifact
    assert artifact["training_summary"]["epochs_run"] >= 1


def test_torch_mlp_load_artifact_roundtrip(tmp_path):
    df = _make_training_frame()
    model = TorchMLPModel(
        hidden_dims=(12, 8),
        epochs=3,
        patience=2,
        batch_size=12,
        device="cpu",
        use_amp=False,
        seed=7,
    ).fit(df.iloc[:48], df.iloc[48:60])
    path = tmp_path / "torch_model.pt"
    model.save_artifact(path)

    loaded = TorchMLPModel.load_artifact(path, device="cpu")
    original_probs = model.predict_proba(df.iloc[60:])
    loaded_probs = loaded.predict_proba(df.iloc[60:])

    np.testing.assert_allclose(original_probs, loaded_probs, rtol=1e-6, atol=1e-6)


def test_torch_mlp_requires_feature_columns():
    df = _make_training_frame().drop(columns=[FEATURE_COLS[0]])
    model = TorchMLPModel(hidden_dims=(8,), epochs=1, device="cpu", use_amp=False)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        model.fit(df.iloc[:40], df.iloc[40:50])


def test_torch_mlp_cuda_request_requires_visible_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="CUDA device was requested"):
        TorchMLPModel(device="cuda")
