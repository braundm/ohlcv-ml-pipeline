"""Report generation: JSON experiment summary and HTML backtest report."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pct3(v: float) -> str:
    return f"{v * 100:.3f}%"


def _fmt(v: float) -> str:
    return f"{v:.4f}"


def _fmt_optional(v: Any) -> str:
    if isinstance(v, int | float) and not math.isnan(float(v)):
        return _fmt(float(v))
    return "n/a"


def _pp(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v * 100:.2f} pp"


def _na_safe(v: float, formatter=_pct3) -> str:
    if math.isnan(v):
        return "n/a"
    return formatter(v)


def _jinja_env() -> Environment:
    return Environment(
        loader=PackageLoader("market_ml_backtester", "templates"),
        autoescape=select_autoescape(["html"]),
    )


def save_experiment_report(
    path: Path,
    params: dict[str, Any],
    ml_metrics: dict[str, Any],
    backtest_metrics: dict[str, Any],
    label_diag: dict[str, Any] | None = None,
    model_diag: dict[str, Any] | None = None,
) -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": params,
        "ml_metrics": ml_metrics,
        "backtest_metrics": backtest_metrics,
        "label_diagnostics": label_diag or {},
        "model_diagnostics": model_diag or {},
    }
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def save_predictions_csv(path: Path, predictions: pd.DataFrame) -> None:
    cols = [
        c
        for c in [
            "close",
            "next_return",
            "true_label",
            "predicted_probability",
            "signal",
            "strategy_return",
        ]
        if c in predictions.columns
    ]
    predictions[cols].to_csv(path)


def save_html_report(
    path: Path,
    params: dict[str, Any],
    ml_metrics: dict[str, Any],
    backtest_metrics: dict[str, Any],
    predictions: pd.DataFrame,
    label_diag: dict[str, Any] | None = None,
    model_diag: dict[str, Any] | None = None,
) -> None:
    label_diag = label_diag or {}
    model_diag = model_diag or {}

    prediction_rows = []
    for date, row in predictions.tail(30).iterrows():
        prediction_rows.append(
            {
                "date": date.date() if hasattr(date, "date") else date,
                "close": f"{row.get('close', 0):.2f}",
                "next_return": f"{row.get('next_return', 0) * 100:.3f}%",
                "true_label": int(row.get("true_label", 0)),
                "prob": f"{row.get('predicted_probability', 0):.4f}",
                "signal": int(row.get("signal", 0)),
                "strategy_return": f"{row.get('strategy_return', 0) * 100:.3f}%",
            }
        )

    chart_labels = json.dumps(
        [str(d.date()) if hasattr(d, "date") else str(d) for d in predictions.index]
    )
    chart_strategy = json.dumps(
        [round(float(v), 4) for v in predictions.get("equity", pd.Series())]
    )
    chart_bh = json.dumps(
        [round(float(v), 4) for v in predictions.get("buy_hold_equity", pd.Series())]
    )

    test_days = int(backtest_metrics.get("test_period_days", 0))
    delta_raw = backtest_metrics.get("benchmark_delta", 0.0)
    training_summary = model_diag.get("training_summary", {})
    training_hidden_dims = training_summary.get("hidden_dims", [])

    context: dict[str, Any] = {
        "instrument": params.get("instrument", "unknown"),
        "date_start": params.get("date_start", ""),
        "date_end": params.get("date_end", ""),
        "model_name": params.get("model_name", ""),
        "threshold": params.get("threshold", ""),
        "transaction_cost": params.get("transaction_cost", ""),
        "total_rows": params.get("total_rows", ""),
        "train_rows": params.get("train_rows", ""),
        "val_rows": params.get("val_rows", ""),
        "test_rows": params.get("test_rows", ""),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "bt_total_return": _pct(backtest_metrics.get("total_return", 0)),
        "bt_buy_and_hold_return": _pct(backtest_metrics.get("buy_and_hold_return", 0)),
        "bt_benchmark_delta": _pp(delta_raw),
        "delta_class": "pos" if delta_raw >= 0 else "neg",
        "bt_test_period_days": str(test_days),
        "bt_sharpe_ratio": _fmt(backtest_metrics.get("sharpe_ratio", 0)),
        "bt_max_drawdown": _pct(backtest_metrics.get("max_drawdown", 0)),
        "bt_win_rate": _pct(backtest_metrics.get("win_rate", 0)),
        "bt_number_of_trades": str(int(backtest_metrics.get("number_of_trades", 0))),
        "bt_signal_changes": str(int(backtest_metrics.get("signal_changes", 0))),
        "bt_market_exposure": _pct(backtest_metrics.get("market_exposure", 0)),
        "bt_average_trade_return": _pct3(backtest_metrics.get("average_trade_return", 0)),
        "bt_annualized_return": _pct(backtest_metrics.get("annualized_return", 0)),
        "annualized_note": (
            "Annualized return based on < 126 trading days — treat with caution on "
            "short test windows."
            if test_days < 126
            else ""
        ),
        "ml_accuracy": _pct(ml_metrics.get("accuracy", 0)),
        "ml_precision": _pct(ml_metrics.get("precision", 0)),
        "ml_recall": _pct(ml_metrics.get("recall", 0)),
        "ml_f1": _pct(ml_metrics.get("f1", 0)),
        "ml_roc_auc": _fmt(ml_metrics.get("roc_auc", 0)),
        "label_test_rows": str(label_diag.get("test_rows", "")),
        "label_positive_label_rate": _pct(label_diag.get("positive_label_rate", 0)),
        "label_negative_label_rate": _pct(label_diag.get("negative_label_rate", 0)),
        "label_avg_next_return": _na_safe(label_diag.get("avg_next_return", float("nan"))),
        "label_avg_next_return_signal_1": _na_safe(
            label_diag.get("avg_next_return_signal_1", float("nan"))
        ),
        "label_avg_next_return_signal_0": _na_safe(
            label_diag.get("avg_next_return_signal_0", float("nan"))
        ),
        "model_avg_prob": _fmt(model_diag.get("avg_predicted_prob", 0)),
        "model_min_prob": _fmt(model_diag.get("min_predicted_prob", 0)),
        "model_max_prob": _fmt(model_diag.get("max_predicted_prob", 0)),
        "model_pct_above_threshold": _pct(model_diag.get("pct_above_threshold", 0)),
        "training_summary": training_summary,
        "training_model_family": training_summary.get("model_family", ""),
        "training_device": training_summary.get("device", ""),
        "training_hidden_dims": ", ".join(str(v) for v in training_hidden_dims),
        "training_epochs_run": str(training_summary.get("epochs_run", "")),
        "training_best_epoch": str(training_summary.get("best_epoch", "")),
        "training_best_val_loss": _fmt_optional(training_summary.get("best_val_loss")),
        "training_final_train_loss": _fmt_optional(training_summary.get("final_train_loss")),
        "training_final_val_loss": _fmt_optional(training_summary.get("final_val_loss")),
        "training_learning_rate": _fmt_optional(training_summary.get("learning_rate")),
        "training_weight_decay": _fmt_optional(training_summary.get("weight_decay")),
        "training_grad_clip_norm": _fmt_optional(training_summary.get("grad_clip_norm")),
        "training_seed": str(training_summary.get("seed", "")),
        "chart_labels": chart_labels,
        "chart_strategy": chart_strategy,
        "chart_bh": chart_bh,
        "prediction_rows": prediction_rows,
    }

    env = _jinja_env()
    template = env.get_template("report.html")
    path.write_text(template.render(**context), encoding="utf-8")
