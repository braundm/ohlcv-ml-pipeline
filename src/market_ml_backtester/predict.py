"""Reload a saved PyTorch artefact and generate predictions for a CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

from market_ml_backtester.data import load_ohlcv_csv
from market_ml_backtester.features import build_features
from market_ml_backtester.labels import add_forward_return_labels
from market_ml_backtester.models.torch_mlp import TorchMLPModel


def predict_from_artifact(
    model_path: str | Path,
    csv_path: str | Path,
    output_path: str | Path,
    transaction_cost: float = 0.001,
    device: str | None = None,
) -> None:
    raw = load_ohlcv_csv(csv_path)
    features = build_features(raw)
    frame = add_forward_return_labels(
        features.join(raw[["close"]], how="left"),
        threshold=transaction_cost,
    )
    model = TorchMLPModel.load_artifact(model_path, device=device)
    out = frame.copy()
    out["predicted_probability"] = model.predict_proba(out)
    out["true_label"] = out["label"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out[["close", "next_return", "true_label", "predicted_probability"]].to_csv(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate predictions from a saved torch_model.pt")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--transaction-cost", type=float, default=0.001, dest="transaction_cost")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    predict_from_artifact(
        args.model_path,
        args.csv,
        args.output,
        transaction_cost=args.transaction_cost,
        device=args.device,
    )


if __name__ == "__main__":
    main()
