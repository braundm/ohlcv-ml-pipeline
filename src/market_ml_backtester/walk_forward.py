"""Walk-forward validation for multi-ticker trading experiments."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from market_ml_backtester.metrics import compute_ml_metrics
from market_ml_backtester.models.sklearn_baseline import SklearnModel
from market_ml_backtester.models.torch_mlp import FEATURE_COLS, TorchMLPModel
from market_ml_backtester.portfolio import (
    apply_portfolio_signals,
    compute_portfolio_metrics,
    drawdown_curve,
    monthly_returns,
    portfolio_equity_curve,
)


@dataclass(frozen=True)
class WalkForwardFold:
    name: str
    train_start: int
    train_end: int
    val_year: int
    test_year: int


@dataclass(frozen=True)
class WalkForwardConfig:
    models: tuple[str, ...]
    thresholds: tuple[float, ...]
    transaction_cost: float
    min_train_years: int
    max_folds: int | None
    optimize_metric: str
    seed: int
    device: str | None
    torch_epochs: int
    torch_patience: int
    torch_batch_size: int
    torch_hidden_dims: tuple[int, ...]
    torch_lr: float
    torch_weight_decay: float


def run_walk_forward_experiment(
    panel: pd.DataFrame,
    output_dir: str | Path,
    config: WalkForwardConfig,
) -> dict[str, Any]:
    """Run expanding-window validation and persist a reproducible experiment."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    folds = build_yearly_folds(panel, config.min_train_years, config.max_folds)
    if not folds:
        raise ValueError("Not enough calendar years to create walk-forward folds.")

    all_rows: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []
    training_history: list[dict[str, Any]] = []
    training_summaries: list[dict[str, Any]] = []
    feature_importance: list[dict[str, Any]] = []

    for fold in folds:
        train, val, test = _split_fold(panel, fold)
        for model_name in config.models:
            model_transaction_cost = (
                0.0 if model_name == "buy_and_hold" else config.transaction_cost
            )
            model, val_pred, test_pred = _fit_and_predict(model_name, train, val, test, config)
            _save_model_artifact(out, model_name, fold.name, model)
            best_threshold, val_metrics = tune_threshold(
                val_pred,
                thresholds=config.thresholds,
                transaction_cost=model_transaction_cost,
                optimize_metric=config.optimize_metric,
            )
            test_result = apply_portfolio_signals(
                test_pred,
                threshold=best_threshold,
                transaction_cost=model_transaction_cost,
            )
            metrics = compute_portfolio_metrics(test_result)
            ml_metrics = _safe_ml_metrics(test_result, best_threshold)

            row = {
                "fold": fold.name,
                "model": model_name,
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "val_year": fold.val_year,
                "test_year": fold.test_year,
                "chosen_threshold": best_threshold,
                "val_score": val_metrics.get(config.optimize_metric, np.nan),
                **{f"test_{k}": v for k, v in metrics.items()},
                **{f"test_ml_{k}": v for k, v in ml_metrics.items() if k != "confusion_matrix"},
            }
            all_rows.append(row)

            tagged = test_result.copy()
            tagged["fold"] = fold.name
            tagged["model"] = model_name
            all_predictions.append(tagged)

            curve = portfolio_equity_curve(test_result)
            curve["fold"] = fold.name
            curve["model"] = model_name
            all_curves.append(curve)

            summary_getter = getattr(model, "get_training_summary", None)
            if callable(summary_getter):
                summary = summary_getter()
                if summary:
                    training_summaries.append({"fold": fold.name, "model": model_name, **summary})
            model_history = getattr(model, "training_history", [])
            for epoch_row in model_history:
                training_history.append({"fold": fold.name, "model": model_name, **epoch_row})

            feature_importance.extend(_feature_importance(model_name, model, train, val, config))

    summary = pd.DataFrame(all_rows)
    predictions = pd.concat(all_predictions).sort_index()
    equity_curves = pd.concat(all_curves).sort_index()

    summary.to_csv(out / "metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv")
    equity_curves.to_csv(out / "equity_curve.csv")
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (out / "config.yaml").write_text(_simple_yaml(asdict(config)))
    (out / "metrics.json").write_text(json.dumps(_summarise_metrics(summary), indent=2))
    if training_summaries:
        pd.DataFrame(training_summaries).to_csv(out / "training_summary.csv", index=False)
    if training_history:
        pd.DataFrame(training_history).to_csv(out / "training_history.csv", index=False)
    if feature_importance:
        pd.DataFrame(feature_importance).to_csv(out / "feature_importance.csv", index=False)

    save_walk_forward_html_report(
        out / "backtest_report.html",
        summary,
        equity_curves,
        feature_importance,
        config,
    )
    return {
        "folds": [asdict(fold) for fold in folds],
        "summary": _summarise_metrics(summary),
        "output_dir": str(out),
    }


def build_yearly_folds(
    panel: pd.DataFrame,
    min_train_years: int = 6,
    max_folds: int | None = None,
) -> list[WalkForwardFold]:
    years = sorted(int(year) for year in panel.index.year.unique())
    if len(years) < min_train_years + 2:
        return []

    folds: list[WalkForwardFold] = []
    first_train_year = years[0]
    last_year = years[-1]
    for val_year in range(first_train_year + min_train_years, last_year):
        test_year = val_year + 1
        if test_year not in years or val_year not in years:
            continue
        folds.append(
            WalkForwardFold(
                name=f"train_{first_train_year}_{val_year - 1}__val_{val_year}__test_{test_year}",
                train_start=first_train_year,
                train_end=val_year - 1,
                val_year=val_year,
                test_year=test_year,
            )
        )
        if max_folds is not None and len(folds) >= max_folds:
            break
    return folds


def tune_threshold(
    validation_predictions: pd.DataFrame,
    thresholds: Iterable[float],
    transaction_cost: float,
    optimize_metric: str = "sharpe_ratio",
) -> tuple[float, dict[str, Any]]:
    """Choose a trading threshold using validation data only."""
    best_threshold = 0.5
    best_metrics: dict[str, Any] = {}
    best_score = -float("inf")

    for threshold in thresholds:
        result = apply_portfolio_signals(validation_predictions, threshold, transaction_cost)
        metrics = compute_portfolio_metrics(result)
        score = float(metrics.get(optimize_metric, -float("inf")))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def save_walk_forward_html_report(
    path: Path,
    summary: pd.DataFrame,
    equity_curves: pd.DataFrame,
    feature_importance: list[dict[str, Any]],
    config: WalkForwardConfig,
) -> None:
    """Write a compact standalone HTML report for walk-forward experiments."""
    pivot = (
        summary.groupby("model")
        .agg(
            folds=("fold", "nunique"),
            avg_return=("test_total_return", "mean"),
            avg_buy_hold=("test_buy_and_hold_return", "mean"),
            avg_delta=("test_benchmark_delta", "mean"),
            avg_sharpe=("test_sharpe_ratio", "mean"),
            worst_drawdown=("test_max_drawdown", "min"),
            avg_trades=("test_number_of_trades", "mean"),
            avg_threshold=("chosen_threshold", "mean"),
        )
        .sort_values("avg_sharpe", ascending=False)
    )
    importance = pd.DataFrame(feature_importance)
    if not importance.empty:
        importance = importance.groupby(["model", "feature"], as_index=False)["importance"].mean()
        importance = importance.sort_values(["model", "importance"], ascending=[True, False])

    best_model = str(pivot.index[0]) if not pivot.empty else ""
    best_curves = equity_curves[equity_curves["model"] == best_model]
    if not best_curves.empty:
        curve = best_curves.groupby(best_curves.index).agg(
            strategy_return=("strategy_return", "mean"),
            buy_hold_return=("buy_hold_return", "mean"),
            equity=("equity", "mean"),
            buy_hold_equity=("buy_hold_equity", "mean"),
            market_exposure=("market_exposure", "mean"),
            active_tickers=("active_tickers", "mean"),
        )
        monthly = monthly_returns(curve).tail(18)
        drawdown = drawdown_curve(curve).tail(10)
    else:
        monthly = pd.DataFrame()
        drawdown = pd.DataFrame()

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Walk-forward backtest report</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; color: #222; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; }}
th, td {{ border: 1px solid #ddd; padding: .45rem .6rem; text-align: right; font-size: .9rem; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #f5f7fa; }}
.note {{ padding: .8rem 1rem; background: #fff7df; border-left: 4px solid #d89b00; }}
</style>
</head>
<body>
<h1>Walk-forward backtest report</h1>
<p class="note">Research backtest only. This is not a production trading strategy.</p>
<p>Models: {", ".join(config.models)}. Thresholds tuned on validation only.</p>
<h2>Model comparison</h2>
{_format_percent_table(pivot)}
<h2>Fold details</h2>
{_format_percent_table(summary)}
<h2>Recent monthly returns for best model: {best_model}</h2>
{_format_percent_table(monthly)}
<h2>Recent drawdown snapshot</h2>
{_format_percent_table(drawdown)}
<h2>Feature importance</h2>
{_format_percent_table(importance.head(40))}
</body>
</html>"""
    path.write_text(html)


def _split_fold(panel: pd.DataFrame, fold: WalkForwardFold) -> tuple[pd.DataFrame, ...]:
    years = panel.index.year
    train = panel[(years >= fold.train_start) & (years <= fold.train_end)].copy()
    val = panel[years == fold.val_year].copy()
    test = panel[years == fold.test_year].copy()
    return train, val, test


def _save_model_artifact(out: Path, model_name: str, fold_name: str, model: Any) -> None:
    save_artifact = getattr(model, "save_artifact", None)
    if not callable(save_artifact):
        return
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_artifact(model_dir / f"{model_name}__{fold_name}.pt")


def _fit_and_predict(
    model_name: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    config: WalkForwardConfig,
) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    if model_name == "buy_and_hold" or model_name == "always_long":
        model = {"name": model_name}
        return model, _constant_predictions(val, 1.0), _constant_predictions(test, 1.0)
    if model_name == "random_signal":
        return (
            {"name": model_name},
            _random_predictions(val, config.seed),
            _random_predictions(test, config.seed + 1),
        )
    if model_name == "ma_crossover":
        return (
            {"name": model_name},
            _ma_predictions(val),
            _ma_predictions(test),
        )
    if model_name == "sklearn_logistic":
        model = SklearnModel("logistic").fit(train, val, include_val=False)
    elif model_name == "sklearn_random_forest":
        model = SklearnModel("random_forest").fit(train, val, include_val=False)
    elif model_name == "torch_mlp":
        model = TorchMLPModel(
            hidden_dims=config.torch_hidden_dims,
            lr=config.torch_lr,
            weight_decay=config.torch_weight_decay,
            epochs=config.torch_epochs,
            patience=config.torch_patience,
            batch_size=config.torch_batch_size,
            device=config.device,
            seed=config.seed,
        ).fit(train, val)
    else:
        raise ValueError(f"Unknown walk-forward model: {model_name}")

    return model, _model_predictions(model, val), _model_predictions(model, test)


def _model_predictions(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["predicted_probability"] = model.predict_proba(frame)
    out["true_label"] = out["label"]
    return out


def _constant_predictions(frame: pd.DataFrame, probability: float) -> pd.DataFrame:
    out = frame.copy()
    out["predicted_probability"] = probability
    out["true_label"] = out["label"]
    return out


def _random_predictions(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(seed)
    out["predicted_probability"] = rng.uniform(0.0, 1.0, len(out))
    out["true_label"] = out["label"]
    return out


def _ma_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["predicted_probability"] = (out["ma_ratio_5_20"] > 1.0).astype(float)
    out["true_label"] = out["label"]
    return out


def _safe_ml_metrics(result: pd.DataFrame, threshold: float) -> dict[str, Any]:
    y_true = result["true_label"].to_numpy()
    y_prob = result["predicted_probability"].to_numpy()
    y_pred = (y_prob > threshold).astype(int)
    if len(np.unique(y_true)) < 2:
        return {"accuracy": float((y_true == y_pred).mean())}
    return compute_ml_metrics(y_true, y_pred, y_prob)


def _feature_importance(
    model_name: str,
    model: Any,
    train: pd.DataFrame,
    val: pd.DataFrame,
    config: WalkForwardConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if model_name == "sklearn_logistic":
        coef = model.clf.coef_[0]
        for feature, value in zip(FEATURE_COLS, coef, strict=False):
            rows.append({"model": model_name, "feature": feature, "importance": float(value)})
    elif model_name == "sklearn_random_forest":
        for feature, value in zip(FEATURE_COLS, model.clf.feature_importances_, strict=False):
            rows.append({"model": model_name, "feature": feature, "importance": float(value)})
    elif model_name == "torch_mlp":
        rows.extend(_permutation_importance(model_name, model, val, config))
    return rows


def _permutation_importance(
    model_name: str,
    model: Any,
    val: pd.DataFrame,
    config: WalkForwardConfig,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(config.seed)
    base = _model_predictions(model, val)
    threshold, _ = tune_threshold(base, config.thresholds, config.transaction_cost)
    base_score = compute_portfolio_metrics(
        apply_portfolio_signals(base, threshold, config.transaction_cost)
    ).get(config.optimize_metric, 0.0)

    rows = []
    for feature in FEATURE_COLS:
        shuffled = val.copy()
        shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
        pred = _model_predictions(model, shuffled)
        score = compute_portfolio_metrics(
            apply_portfolio_signals(pred, threshold, config.transaction_cost)
        ).get(config.optimize_metric, 0.0)
        rows.append(
            {
                "model": model_name,
                "feature": feature,
                "importance": float(base_score - score),
            }
        )
    return rows


def _summarise_metrics(summary: pd.DataFrame) -> dict[str, Any]:
    grouped = summary.groupby("model").agg(
        folds=("fold", "nunique"),
        avg_total_return=("test_total_return", "mean"),
        avg_buy_and_hold_return=("test_buy_and_hold_return", "mean"),
        avg_benchmark_delta=("test_benchmark_delta", "mean"),
        avg_sharpe=("test_sharpe_ratio", "mean"),
        worst_drawdown=("test_max_drawdown", "min"),
        avg_market_exposure=("test_market_exposure", "mean"),
    )
    return grouped.to_dict(orient="index")


def _format_percent_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p>n/a</p>"
    display = df.copy()
    for col in display.columns:
        if any(key in col for key in ["return", "delta", "drawdown", "rate", "exposure"]):
            display[col] = display[col].map(
                lambda v: f"{float(v) * 100:.2f}%" if pd.notna(v) else ""
            )
        elif pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda v: f"{float(v):.4f}" if pd.notna(v) else "")
    return display.to_html(escape=True)


def _simple_yaml(data: dict[str, Any]) -> str:
    lines = []
    for key, value in data.items():
        if isinstance(value, tuple | list):
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {item}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines) + "\n"
