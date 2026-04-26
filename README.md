# ohlcv-ml-pipeline

This is a portfolio project I built to practice financial ML pipelines, backtesting,
walk-forward validation, and honest model evaluation on OHLCV data.

It can run a small single-instrument demo from a bundled synthetic CSV, or download real
Yahoo Finance data for a mixed US + Warsaw Stock Exchange universe and compare several
benchmarks against a PyTorch model.

The Python package is named `market_ml_backtester`.

## Current Implementation

- OHLCV CSV loading and validation.
- Leakage-safe rolling features: returns, volatility, moving-average ratio, momentum, volume z-score.
- Next-day binary labels based only on future return after the current close.
- Single split mode for quick experiments.
- Multi-ticker walk-forward mode:
  - train 2010-2015, validate 2016, test 2017
  - train 2010-2016, validate 2017, test 2018
  - and so on
- Validation-only threshold tuning, so the test set is not used to pick the trading threshold.
- Benchmarks:
  - buy and hold
  - always long with transaction cost
  - random signal
  - moving-average crossover
  - logistic regression
  - random forest
  - PyTorch residual MLP
- Experiment tracking under `reports/experiments/...`.
- HTML reports, metrics CSV/JSON, predictions, equity curves, training history, and feature importance.

## PyTorch Model

The PyTorch model is a residual tabular MLP using:

- `torch.nn.Module`
- `Linear`, `LayerNorm`, `SiLU`, `Dropout`
- residual blocks
- `BCEWithLogitsLoss`
- positive-class weighting
- AdamW
- `ReduceLROnPlateau`
- gradient clipping
- early stopping with best-weight restore
- deterministic seeds
- optional CUDA automatic mixed precision
- `torch.save` / reloadable `torch_model.pt`

CUDA is supported by the code through `--device cuda`. The machine running the experiment still needs
a working NVIDIA driver and a CUDA-visible GPU.

On Arch Linux with NVIDIA, first verify that the driver and PyTorch can see the GPU:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

If `nvidia-smi` cannot communicate with the driver and `/dev/nvidia*` is missing, create the
NVIDIA device nodes:

```bash
sudo nvidia-modprobe -c0 -u
```

For a persistent fix, create a small systemd service:

```bash
sudo tee /etc/systemd/system/nvidia-devnodes.service >/dev/null <<'EOF'
[Unit]
Description=Create NVIDIA device nodes for CUDA
After=systemd-modules-load.service
Before=display-manager.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-modprobe -c0 -u
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now nvidia-devnodes.service
```

CUDA smoke test:

```bash
python -m market_ml_backtester.cli run \
  --csv data/sample/synthetic_spy_like_ohlcv.csv \
  --model torch_mlp \
  --device cuda \
  --epochs 2 \
  --patience 1 \
  --batch-size 16 \
  --hidden-dims 16,8 \
  --output-dir /tmp/market-ml-cuda-smoke
```

The training summary should include `device: cuda`.

## Install

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
python -m ruff format --check src tests
```

Or:

```bash
make install
make test
make lint
```

## Quick Synthetic Demo

```bash
make run-demo
```

This writes:

```text
reports/torch_v1/backtest_report.html
reports/torch_v1/experiment_report.json
reports/torch_v1/predictions.csv
reports/torch_v1/training_history.csv
reports/torch_v1/torch_model.pt
```

## Real Multi-Ticker Data

Download a default universe of 20 tickers:

- US: `SPY`, `QQQ`, `AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `META`, `JPM`, `XOM`
- Poland / GPW via Yahoo `.WA`: `PKO.WA`, `PZU.WA`, `PKN.WA`, `CDR.WA`, `DNP.WA`,
  `KGH.WA`, `LPP.WA`, `PEO.WA`, `CPS.WA`, `MBK.WA`

```bash
make download-data
```

Files are saved to `data/raw/yfinance/`. This directory is intentionally gitignored.

## Walk-Forward Experiment

CPU-friendly run:

```bash
make walk-forward
```

CUDA-oriented run:

```bash
make walk-forward-cuda
```

Equivalent direct command:

```bash
python -m market_ml_backtester.cli walk-forward \
  --data-dir data/raw/yfinance \
  --output-dir reports/experiments/walk_forward_v1 \
  --models buy_and_hold,always_long,random_signal,ma_crossover,sklearn_logistic,sklearn_random_forest,torch_mlp \
  --threshold-grid 0.45,0.50,0.55,0.60,0.65 \
  --epochs 500 \
  --patience 80 \
  --batch-size 256 \
  --hidden-dims 512,256,128,64
```

Each experiment writes:

```text
config.json
config.yaml
metrics.json
metrics.csv
predictions.csv
equity_curve.csv
training_summary.csv
training_history.csv
feature_importance.csv
backtest_report.html
```

## Compare Experiments

```bash
python -m market_ml_backtester.compare_experiments \
  reports/experiments/walk_forward_v1 \
  --output reports/experiments/comparison.csv
```

## Reload A Saved PyTorch Model

```bash
python -m market_ml_backtester.predict \
  --model-path reports/torch_v1/torch_model.pt \
  --csv data/sample/synthetic_spy_like_ohlcv.csv \
  --output reports/torch_v1/reloaded_predictions.csv
```

## What The Reports Show

- data period and fold years
- model comparison table
- chosen threshold per fold
- return, Sharpe, max drawdown, market exposure, trades
- benchmark delta versus buy and hold
- fold-level classification metrics
- monthly returns for the best model
- drawdown snapshot
- feature importance
- warning that this is not a production strategy

## Notes

This is a research/backtesting project, not a production trading system. It has no slippage model,
no shorting, no leverage, no portfolio optimizer, and no broker integration. The point is to show
the full ML workflow: data, features, validation, model training, benchmark comparison, artefacts,
and reproducible reports.
