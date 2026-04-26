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
from market_ml_backtester.market_data import download_yfinance_ohlcv, parse_tickers
from market_ml_backtester.metrics import (
    compute_backtest_metrics,
    compute_label_diagnostics,
    compute_ml_metrics,
    compute_model_diagnostics,
)
from market_ml_backtester.panel import build_panel_dataset, list_csv_files
from market_ml_backtester.report import (
    save_experiment_report,
    save_html_report,
    save_predictions_csv,
)
from market_ml_backtester.split import chronological_train_val_test_split
from market_ml_backtester.walk_forward import WalkForwardConfig, run_walk_forward_experiment

SUPPORTED_MODELS = {
    "torch_mlp",
    "sklearn_logistic",
    "sklearn_random_forest",
}

WALK_FORWARD_MODELS = {
    "buy_and_hold",
    "always_long",
    "random_signal",
    "ma_crossover",
    "sklearn_logistic",
    "sklearn_random_forest",
    "torch_mlp",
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


def _parse_csv_list(value: str) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        raise argparse.ArgumentTypeError("Expected at least one comma-separated value.")
    return items


def _parse_float_grid(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated floats.") from exc
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one threshold.")
    return values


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


def _download(args: argparse.Namespace) -> None:
    tickers = parse_tickers(args.tickers)
    print(f"Downloading {len(tickers)} tickers to {args.output_dir}")
    results = download_yfinance_ohlcv(
        tickers,
        output_dir=args.output_dir,
        start=args.start,
        end=args.end,
    )
    for result in results:
        print(
            f"  {result.ticker:10s} rows={result.rows:5d} "
            f"{result.start} -> {result.end} | {result.path}"
        )


def _walk_forward(args: argparse.Namespace) -> None:
    csv_paths = list_csv_files(args.data_dir)
    if not csv_paths:
        raise SystemExit(f"No CSV files found in {args.data_dir}")

    panel = build_panel_dataset(
        csv_paths,
        transaction_cost=args.transaction_cost,
        min_rows_per_ticker=args.min_rows_per_ticker,
    )
    models = tuple(args.models)
    unknown = sorted(set(models) - WALK_FORWARD_MODELS)
    if unknown:
        raise SystemExit(f"Unknown walk-forward models: {unknown}")

    config = WalkForwardConfig(
        models=models,
        thresholds=tuple(args.threshold_grid),
        transaction_cost=args.transaction_cost,
        min_train_years=args.min_train_years,
        max_folds=args.max_folds,
        optimize_metric=args.optimize_metric,
        seed=args.seed,
        device=args.device,
        torch_epochs=args.epochs,
        torch_patience=args.patience,
        torch_batch_size=args.batch_size,
        torch_hidden_dims=args.hidden_dims or (512, 256, 128, 64),
        torch_lr=args.learning_rate,
        torch_weight_decay=args.weight_decay,
    )

    print(
        f"Panel rows={len(panel)} tickers={panel['ticker'].nunique()} "
        f"years={panel.index.year.min()}-{panel.index.year.max()}"
    )
    print(f"Running walk-forward models: {', '.join(models)}")
    result = run_walk_forward_experiment(panel, args.output_dir, config)
    print(json.dumps(result["summary"], indent=2))
    print(f"\nExperiment saved to: {Path(args.output_dir).resolve()}")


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

    download_parser = sub.add_parser("download", help="Download real OHLCV data with yfinance.")
    download_parser.add_argument(
        "--tickers",
        default=None,
        help="Comma-separated tickers. Default is a mixed US + GPW universe.",
    )
    download_parser.add_argument("--start", default="2010-01-01", help="Start date.")
    download_parser.add_argument("--end", default=None, help="End date, exclusive.")
    download_parser.add_argument(
        "--output-dir",
        default="data/raw/yfinance",
        dest="output_dir",
        help="Output directory for one CSV per ticker.",
    )

    wf_parser = sub.add_parser(
        "walk-forward",
        help="Run expanding-window multi-ticker walk-forward experiments.",
    )
    wf_parser.add_argument("--data-dir", default="data/raw/yfinance")
    wf_parser.add_argument("--output-dir", default="reports/experiments/walk_forward_v1")
    wf_parser.add_argument(
        "--models",
        type=_parse_csv_list,
        default=(
            "buy_and_hold",
            "random_signal",
            "ma_crossover",
            "sklearn_logistic",
            "sklearn_random_forest",
            "torch_mlp",
        ),
        help="Comma-separated model names.",
    )
    wf_parser.add_argument(
        "--threshold-grid",
        type=_parse_float_grid,
        default=(0.45, 0.50, 0.55, 0.60, 0.65),
        dest="threshold_grid",
        help="Comma-separated thresholds tuned on validation only.",
    )
    wf_parser.add_argument("--transaction-cost", type=float, default=0.001, dest="transaction_cost")
    wf_parser.add_argument("--min-train-years", type=int, default=6, dest="min_train_years")
    wf_parser.add_argument("--max-folds", type=int, default=None, dest="max_folds")
    wf_parser.add_argument(
        "--optimize-metric",
        default="sharpe_ratio",
        choices=("sharpe_ratio", "total_return", "benchmark_delta"),
        dest="optimize_metric",
    )
    wf_parser.add_argument(
        "--min-rows-per-ticker",
        type=int,
        default=252,
        dest="min_rows_per_ticker",
    )
    wf_parser.add_argument("--epochs", type=int, default=500)
    wf_parser.add_argument("--patience", type=int, default=80)
    wf_parser.add_argument("--batch-size", type=int, default=256, dest="batch_size")
    wf_parser.add_argument(
        "--hidden-dims",
        type=_parse_hidden_dims,
        default=(512, 256, 128, 64),
        dest="hidden_dims",
    )
    wf_parser.add_argument("--learning-rate", type=float, default=2e-4, dest="learning_rate")
    wf_parser.add_argument("--weight-decay", type=float, default=1e-4, dest="weight_decay")
    wf_parser.add_argument("--seed", type=int, default=42)
    wf_parser.add_argument("--device", default=None)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command == "run":
            _run(args)
        elif args.command == "download":
            _download(args)
        elif args.command == "walk-forward":
            _walk_forward(args)
        else:
            raise SystemExit(f"Unknown command: {args.command}")
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()
