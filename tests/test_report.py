"""Tests for generated HTML report content and structure."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from market_ml_backtester.report import save_experiment_report, save_html_report


def _make_predictions(n=30):
    np.random.seed(42)
    dates = pd.date_range("2023-06-01", periods=n, freq="B")
    probs = np.random.uniform(0.4, 0.8, n)
    next_ret = np.random.normal(0.001, 0.01, n)
    signals = (probs > 0.55).astype(int)
    strategy_ret = signals * next_ret - 0.001 * (pd.Series(signals).diff().fillna(0).abs().values)
    return pd.DataFrame(
        {
            "close": np.cumprod(1 + next_ret) * 100,
            "next_return": next_ret,
            "true_label": (next_ret > 0.001).astype(int),
            "predicted_probability": probs,
            "signal": signals,
            "strategy_return": strategy_ret,
            "equity": np.cumprod(1 + strategy_ret),
            "buy_hold_equity": np.cumprod(1 + next_ret),
        },
        index=dates,
    )


def _make_params():
    return {
        "instrument": "test_instrument",
        "model_name": "torch_mlp",
        "threshold": 0.55,
        "transaction_cost": 0.001,
        "date_start": "2023-06-01",
        "date_end": "2023-07-31",
        "total_rows": 100,
        "train_rows": 70,
        "val_rows": 15,
        "test_rows": 15,
    }


def _make_metrics():
    ml = {
        "accuracy": 0.6,
        "precision": 0.65,
        "recall": 0.7,
        "f1": 0.67,
        "roc_auc": 0.62,
        "confusion_matrix": [[5, 3], [2, 10]],
    }
    bt = {
        "total_return": 0.05,
        "buy_and_hold_return": 0.08,
        "benchmark_delta": -0.03,
        "annualized_return": 0.25,
        "sharpe_ratio": 1.2,
        "max_drawdown": -0.04,
        "win_rate": 0.6,
        "number_of_trades": 5,
        "signal_changes": 9,
        "average_trade_return": 0.003,
        "market_exposure": 0.55,
        "test_period_days": 30,
    }
    label_diag = {
        "test_rows": 30,
        "positive_label_rate": 0.6,
        "negative_label_rate": 0.4,
        "avg_next_return": 0.001,
        "avg_next_return_signal_1": 0.002,
        "avg_next_return_signal_0": -0.001,
    }
    model_diag = {
        "avg_predicted_prob": 0.57,
        "min_predicted_prob": 0.41,
        "max_predicted_prob": 0.79,
        "pct_above_threshold": 0.55,
    }
    return ml, bt, label_diag, model_diag


def _generate_html() -> str:
    predictions = _make_predictions()
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.html"
        save_html_report(
            path, params, ml, bt, predictions, label_diag=label_diag, model_diag=model_diag
        )
        return path.read_text(encoding="utf-8")


# --- Content sanity ---


def test_no_live_server_scripts():
    html = _generate_html()
    assert "live-server" not in html.lower()
    assert "websocket" not in html.lower()


def test_html_report_supports_unicode_with_legacy_windows_encoding(tmp_path, monkeypatch):
    """Export UTF-8 even when the system's default text encoding is CP1252."""
    original_write_text = Path.write_text

    def legacy_write_text(path, data, encoding=None, errors=None, newline=None):
        return original_write_text(
            path, data, encoding=encoding or "cp1252", errors=errors, newline=newline
        )

    monkeypatch.setattr(Path, "write_text", legacy_write_text)
    params = _make_params()
    params["instrument"] = "Łódź → GPW"
    ml, bt, label_diag, model_diag = _make_metrics()
    path = tmp_path / "unicode_report.html"

    save_html_report(
        path, params, ml, bt, _make_predictions(), label_diag=label_diag, model_diag=model_diag
    )

    html = path.read_bytes().decode("utf-8")
    assert "Łódź → GPW" in html
    assert '<meta charset="utf-8">' in html.lower()
    assert "livereload" not in html.lower()


def test_no_dramatic_disclaimer():
    html = _generate_html()
    # These specific phrases should not appear
    for phrase in (
        "This report does not represent a profitable trading strategy",
        "ML workflow demonstration purposes",
        "Research use only",
    ):
        assert phrase not in html, f"Unwanted phrase found: {phrase!r}"


def test_notes_section_present():
    html = _generate_html()
    assert "Simple daily long/cash backtest" in html


def test_benchmark_delta_present():
    html = _generate_html()
    assert "Benchmark delta" in html
    # delta is -3.00 pp
    assert "-3.00 pp" in html


def test_benchmark_delta_positive_formatting():
    predictions = _make_predictions()
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    bt["benchmark_delta"] = 0.025  # positive delta
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.html"
        save_html_report(
            path, params, ml, bt, predictions, label_diag=label_diag, model_diag=model_diag
        )
        html = path.read_text(encoding="utf-8")
    assert "+2.50 pp" in html


def test_label_diagnostics_section_present():
    html = _generate_html()
    assert "Positive label rate" in html
    assert "Negative label rate" in html
    assert "Avg next-day return" in html


def test_model_diagnostics_section_present():
    html = _generate_html()
    assert "Avg predicted probability" in html
    assert "Rows above threshold" in html


def test_training_diagnostics_section_present_when_available():
    predictions = _make_predictions()
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    model_diag["training_summary"] = {
        "model_family": "residual_torch_mlp",
        "device": "cpu",
        "hidden_dims": [128, 64, 32],
        "epochs_run": 42,
        "best_epoch": 17,
        "best_val_loss": 0.5123,
        "final_train_loss": 0.401,
        "final_val_loss": 0.533,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "grad_clip_norm": 1.0,
        "seed": 42,
    }
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.html"
        save_html_report(
            path, params, ml, bt, predictions, label_diag=label_diag, model_diag=model_diag
        )
        html = path.read_text(encoding="utf-8")

    assert "PyTorch training diagnostics" in html
    assert "residual_torch_mlp" in html
    assert "128, 64, 32" in html


def test_market_exposure_present():
    html = _generate_html()
    assert "Market exposure" in html


def test_instrument_name_in_title():
    html = _generate_html()
    assert "test_instrument" in html


def test_equity_curve_present():
    html = _generate_html()
    assert "equityChart" in html
    assert "chart.js" in html.lower() or "chart.umd" in html


# --- Experiment report JSON ---


def test_experiment_report_json_structure():
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.json"
        save_experiment_report(path, params, ml, bt, label_diag, model_diag)
        data = json.loads(path.read_text(encoding="utf-8"))
    assert "generated_at" in data
    assert "parameters" in data
    assert "ml_metrics" in data
    assert "backtest_metrics" in data
    assert "label_diagnostics" in data
    assert "model_diagnostics" in data


def test_experiment_report_contains_benchmark_delta():
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.json"
        save_experiment_report(path, params, ml, bt, label_diag, model_diag)
        data = json.loads(path.read_text(encoding="utf-8"))
    assert "benchmark_delta" in data["backtest_metrics"]


def test_experiment_report_optional_diags_default_empty():
    params = _make_params()
    ml, bt, _, _ = _make_metrics()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.json"
        save_experiment_report(path, params, ml, bt)  # no diag kwargs
        data = json.loads(path.read_text(encoding="utf-8"))
    assert data["label_diagnostics"] == {}
    assert data["model_diagnostics"] == {}


# --- Short test window note ---


def test_short_window_note_shown():
    predictions = _make_predictions(n=30)
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    bt["test_period_days"] = 50  # < 126
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.html"
        save_html_report(
            path, params, ml, bt, predictions, label_diag=label_diag, model_diag=model_diag
        )
        html = path.read_text(encoding="utf-8")
    assert "126" in html


def test_long_window_no_caution_note():
    predictions = _make_predictions(n=30)
    params = _make_params()
    ml, bt, label_diag, model_diag = _make_metrics()
    bt["test_period_days"] = 200  # >= 126
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.html"
        save_html_report(
            path, params, ml, bt, predictions, label_diag=label_diag, model_diag=model_diag
        )
        html = path.read_text(encoding="utf-8")
    assert "treat with caution" not in html
