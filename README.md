# ohlcv-ml-pipeline

Version `1.0.0` is a small but complete Python project for testing ML models on OHLCV data.

It takes a CSV file, builds time-series features, creates next-day labels, trains a model, converts probabilities into long/cash signals, and writes a backtest report.

The Python package is named `market_ml_backtester`.

## Why I built it

I wanted a small project for practicing:

- time-series feature engineering without look-ahead
- chronological train/validation/test splits
- PyTorch tabular model training with early stopping
- basic backtest metrics and benchmark comparison against buy & hold
- structured reporting (JSON + CSV + HTML)

## What it does

1. Loads OHLCV data from CSV.
2. Builds 14 rolling features: returns (1/3/5/10/20d), volatility, MA ratio, momentum, volume z-score.
3. Labels each day: `1` if next-day return exceeds the transaction cost threshold.
4. Splits data chronologically — no shuffling, no look-ahead.
5. Trains a sklearn baseline (`LogisticRegression` or `RandomForest`) or a v1 PyTorch residual MLP.
6. Converts predicted probabilities into long/cash signals at a configurable threshold.
7. Runs a backtest: earns next-day return when long, applies transaction cost on position changes.
8. Saves CSV, JSON, HTML, PyTorch training history, and a torch model artefact.

## Release v1 highlights

- PyTorch residual MLP for tabular time-series features.
- `BCEWithLogitsLoss` with positive-class weighting for safer imbalanced training.
- AdamW optimizer, validation-driven `ReduceLROnPlateau`, gradient clipping, early stopping, and deterministic seeding.
- Optional CUDA automatic mixed precision through `--no-amp` / default AMP on CUDA.
- Exported `torch_model.pt` with weights, feature names, scaler statistics, config, training summary, and training history.
- Training diagnostics in both `experiment_report.json` and `backtest_report.html`.

## Sample data

`data/sample/synthetic_spy_like_ohlcv.csv` is synthetic SPY-like daily OHLCV data.
It is included only so the pipeline can be run without downloading anything external.

## Quick start

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

```bash
python -m market_ml_backtester.cli run \
  --csv data/sample/synthetic_spy_like_ohlcv.csv \
  --model torch_mlp \
  --epochs 120 \
  --patience 25 \
  --batch-size 32 \
  --hidden-dims 128,64,32 \
  --learning-rate 0.0003 \
  --weight-decay 0.0001 \
  --threshold 0.50 \
  --transaction-cost 0.001 \
  --output-dir reports/torch_v1
```

Or use Make:

```bash
make install
make test
make run-demo
```

Available models: `torch_mlp`, `sklearn_logistic`, `sklearn_random_forest`.

## Outputs

| File | Contents |
|---|---|
| `predictions.csv` | Per-day: close, next_return, true_label, predicted_probability, signal, strategy_return |
| `experiment_report.json` | Parameters, classification metrics, backtest metrics, label and model diagnostics |
| `backtest_report.html` | Benchmark comparison, metrics, equity curve, diagnostics, last 30 predictions |
| `training_summary.json` | PyTorch model family, device, hidden layers, epochs, best validation loss, optimizer settings |
| `training_history.json` | Per-epoch train/validation loss, validation accuracy, positive prediction rate, learning rate |
| `training_history.csv` | Same training history in spreadsheet-friendly form |
| `torch_model.pt` | PyTorch state dict plus feature columns, scaler stats, config, and diagnostics |

Example output: [`docs/examples/logistic_v01/backtest_report.html`](docs/examples/logistic_v01/backtest_report.html)

## What the HTML report shows

- **Benchmark comparison**: strategy total return vs buy & hold, delta in percentage points (green/red)
- **Classification metrics**: accuracy, precision, recall, F1, ROC AUC
- **Backtest metrics**: Sharpe, max drawdown, win rate, market exposure, trades, avg return on active days
- **Label diagnostics**: positive/negative label rates, avg next-day return by signal group
- **Model diagnostics**: predicted probability distribution, share of rows above threshold
- **PyTorch training diagnostics**: architecture, device, epochs, validation loss, optimizer settings
- **Equity curve**: strategy vs buy & hold on the test set

The included sample run does not beat buy & hold. That is expected and visible in the benchmark delta.

## Current limitations

- daily long/cash only — no short selling, no leverage
- fixed transaction cost per position change, no slippage model
- chronological split only — no walk-forward validation
- small synthetic dataset

## Next steps after v1

- walk-forward / expanding-window validation
- experiment comparison table across runs
- feature importance for sklearn models
- PyTorch training loss curves in the HTML report
- model reload/inference command for saved `torch_model.pt`

## Design notes

The project starts with simple tabular models. For this dataset size, a PyTorch MLP is enough to test the training and reporting pipeline. More complex models (LSTM, Transformer) would only make sense after adding more instruments, walk-forward validation, and a larger feature set.
