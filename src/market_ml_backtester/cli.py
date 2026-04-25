"""CLI entry point for market-ml-backtester."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from market_ml_backtester.backtest import run_backtest
from market_ml_backtester.data import load_ohlcv_csv
from market_ml_backtester.features import build_features
from market_ml_backtester.labels import add_forward_return_labels
from market_ml_backtester.metrics import (
    compute_backtest_metrics,
    compute_label_diagnostics,
    compute_ml_metrics,
    compute_model_diagnostics,
)
from market_ml_backtester.report import (
    save_experiment_report,
    save_html_report,
    save_predictions_csv,
)
from market_ml_backtester.split import chronological_train_val_test_split

SUPPORTED_MODELS = {
    "torch_mlp",
    "sklearn_logistic",
    "sklearn_random_forest",
}


def _parse_hidden_dims(value: str | None) -> tuple[int, ...] | None:
    if not value:
        return None

    try:
        dims = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--hidden-dims must be a comma-separated list of integers, e.g. 256,128,64"
        ) from exc

    if not dims or any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError("--hidden-dims values must be positive integers")
    return dims


def _build_model(model_name: str, args: argparse.Namespace | None = None):
    if model_name == "torch_mlp":
        from market_ml_backtester.models.torch_mlp import TorchMLPModel

        if args is None:
            return TorchMLPModel()

        return TorchMLPModel(
            hidden_dims=args.hidden_dims,
            dropout=args.dropout,
            lr=args.learning_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            device=args.device,
            weight_decay=args.weight_decay,
            seed=args.seed,
            grad_clip_norm=args.grad_clip_norm,
            min_delta=args.min_delta,
            use_amp=not args.no_amp,
        )
    elif model_name == "sklearn_logistic":
        from market_ml_backtester.models.sklearn_baseline import SklearnModel

        return SklearnModel("logistic")
    elif model_name == "sklearn_random_forest":
        from market_ml_backtester.models.sklearn_baseline import SklearnModel

        return SklearnModel("random_forest")
    else:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {SUPPORTED_MODELS}")


def _save_training_artifacts(out: Path, model) -> None:
    history = getattr(model, "training_history", [])
    summary_getter = getattr(model, "get_training_summary", None)
    summary = summary_getter() if callable(summary_getter) else {}

    if summary:
        (out / "training_summary.json").write_text(json.dumps(summary, indent=2))

    if history:
        (out / "training_history.json").write_text(json.dumps(history, indent=2))
        with (out / "training_history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    save_artifact = getattr(model, "save_artifact", None)
    if callable(save_artifact):
        save_artifact(out / "torch_model.pt")


def _print_training_summary(model) -> None:
    summary_getter = getattr(model, "get_training_summary", None)
    summary = summary_getter() if callable(summary_getter) else {}
    if not summary:
        return

    print("\n--- PyTorch training summary ---")
    print(f"  {'model_family':20s}: {summary.get('model_family', '')}")
    print(f"  {'device':20s}: {summary.get('device', '')}")
    print(f"  {'hidden_dims':20s}: {summary.get('hidden_dims', '')}")
    print(f"  {'epochs_run':20s}: {summary.get('epochs_run', '')}")
    print(f"  {'best_epoch':20s}: {summary.get('best_epoch', '')}")
    print(f"  {'best_val_loss':20s}: {summary.get('best_val_loss', 0):.6f}")
    print(f"  {'final_val_loss':20s}: {summary.get('final_val_loss', 0):.6f}")


def _run(args: argparse.Namespace) -> None:
    print(f"[1/7] Loading data from {args.csv}")
    raw = load_ohlcv_csv(args.csv)
    instrument = Path(args.csv).stem

    print("[2/7] Building features")
    features = build_features(raw)
    features = features.join(raw[["close"]], how="left")

    print("[3/7] Adding labels")
    labeled = add_forward_return_labels(features, threshold=args.transaction_cost)

    print("[4/7] Splitting data chronologically")
    split = chronological_train_val_test_split(labeled)
    print(f"      train={len(split.train)} | val={len(split.val)} | test={len(split.test)}")

    feature_cols = [c for c in labeled.columns if c not in ("close", "next_return", "label")]

    print(f"[5/7] Training model: {args.model}")
    model = _build_model(args.model, args)
    model.fit(split.train, split.val)
    _print_training_summary(model)

    print("[6/7] Generating predictions on test set")
    test = split.test.copy()
    test["predicted_probability"] = model.predict_proba(test)
    test["true_label"] = test["label"]

    print("[7/7] Running backtest and computing metrics")
    bt_result = run_backtest(
        test,
        threshold=args.threshold,
        transaction_cost=args.transaction_cost,
    )

    y_true = bt_result["true_label"].values
    y_pred = (bt_result["predicted_probability"].values > args.threshold).astype(int)
    y_prob = bt_result["predicted_probability"].values

    ml_metrics = compute_ml_metrics(y_true, y_pred, y_prob)
    bt_metrics = compute_backtest_metrics(
        bt_result["strategy_return"],
        bt_result["next_return"],
        bt_result["signal"],
    )
    label_diag = compute_label_diagnostics(bt_result, threshold=args.threshold)
    model_diag = compute_model_diagnostics(y_prob, threshold=args.threshold)
    summary_getter = getattr(model, "get_training_summary", None)
    training_summary = summary_getter() if callable(summary_getter) else {}
    if training_summary:
        model_diag["training_summary"] = training_summary

    # Print summary
    print("\n--- Classification metrics (test set) ---")
    for k, v in ml_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k:20s}: {v:.4f}")
    print(f"  {'confusion_matrix':20s}: {ml_metrics['confusion_matrix']}")

    print("\n--- Backtest metrics (test set) ---")
    delta = bt_metrics["benchmark_delta"]
    sign = "+" if delta >= 0 else ""
    print(f"  {'strategy_return':25s}: {bt_metrics['total_return'] * 100:.2f}%")
    print(f"  {'buy_and_hold_return':25s}: {bt_metrics['buy_and_hold_return'] * 100:.2f}%")
    print(f"  {'benchmark_delta':25s}: {sign}{delta * 100:.2f} pp")
    for k in ("sharpe_ratio", "max_drawdown", "win_rate", "market_exposure"):
        print(f"  {k:25s}: {bt_metrics[k]:.4f}")
    for k in ("number_of_trades", "signal_changes", "test_period_days"):
        print(f"  {k:25s}: {int(bt_metrics[k])}")

    # Save outputs
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_training_artifacts(out, model)

    params = {
        "instrument": instrument,
        "csv": str(args.csv),
        "model_name": args.model,
        "threshold": args.threshold,
        "transaction_cost": args.transaction_cost,
        "date_start": str(labeled.index[0].date()),
        "date_end": str(labeled.index[-1].date()),
        "total_rows": len(labeled),
        "train_rows": len(split.train),
        "val_rows": len(split.val),
        "test_rows": len(split.test),
        "feature_cols": feature_cols,
    }

    save_experiment_report(
        out / "experiment_report.json",
        params,
        ml_metrics,
        bt_metrics,
        label_diag,
        model_diag,
    )
    save_predictions_csv(out / "predictions.csv", bt_result)
    save_html_report(
        out / "backtest_report.html",
        params,
        ml_metrics,
        bt_metrics,
        bt_result,
        label_diag=label_diag,
        model_diag=model_diag,
    )

    print(f"\nReports saved to: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="market_ml_backtester",
        description="OHLCV → features → model → backtest → report.",
    )
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser("run", help="Run an experiment end-to-end.")
    run_parser.add_argument("--csv", required=True, help="Path to OHLCV CSV file.")
    run_parser.add_argument(
        "--model",
        required=True,
        choices=sorted(SUPPORTED_MODELS),
        help="Model to train.",
    )
    run_parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="Probability threshold for signal=1 (default: 0.55).",
    )
    run_parser.add_argument(
        "--transaction-cost",
        type=float,
        default=0.001,
        dest="transaction_cost",
        help="One-way transaction cost fraction (default: 0.001).",
    )
    run_parser.add_argument(
        "--output-dir",
        default="reports/experiment",
        dest="output_dir",
        help="Directory for output files (default: reports/experiment).",
    )
    torch_group = run_parser.add_argument_group("torch_mlp options")
    torch_group.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Maximum PyTorch training epochs (default: 300).",
    )
    torch_group.add_argument(
        "--batch-size",
        type=int,
        default=64,
        dest="batch_size",
        help="PyTorch batch size (default: 64).",
    )
    torch_group.add_argument(
        "--hidden-dims",
        type=_parse_hidden_dims,
        default=None,
        dest="hidden_dims",
        help="Comma-separated hidden layer sizes for torch_mlp, e.g. 256,128,64.",
    )
    torch_group.add_argument(
        "--dropout",
        type=float,
        default=0.25,
        help="PyTorch dropout probability (default: 0.25).",
    )
    torch_group.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        dest="learning_rate",
        help="AdamW learning rate for torch_mlp (default: 0.0003).",
    )
    torch_group.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        dest="weight_decay",
        help="AdamW weight decay for torch_mlp (default: 0.0001).",
    )
    torch_group.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early-stopping patience for torch_mlp (default: 30).",
    )
    torch_group.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        dest="min_delta",
        help="Minimum validation-loss improvement for early stopping (default: 0.0001).",
    )
    torch_group.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        dest="grad_clip_norm",
        help="Gradient clipping norm for torch_mlp; <=0 disables clipping (default: 1.0).",
    )
    torch_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for PyTorch, NumPy, and Python (default: 42).",
    )
    torch_group.add_argument(
        "--device",
        default=None,
        help="PyTorch device override, e.g. cpu, cuda, cuda:0 (default: auto).",
    )
    torch_group.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision for torch_mlp.",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    _run(args)


if __name__ == "__main__":
    main()
