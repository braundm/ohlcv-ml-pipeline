# Release v1.0.0

`ohlcv-ml-pipeline` v1 is a complete local ML/backtesting workflow:

- CSV OHLCV loading and validation
- leakage-safe rolling feature engineering
- chronological train/validation/test split
- sklearn baselines
- production-style PyTorch residual MLP
- long/cash backtest with transaction costs
- JSON, CSV, HTML, and PyTorch artefact outputs

## PyTorch v1 Model

The `torch_mlp` model now uses:

- residual MLP blocks with `LayerNorm`, `SiLU`, and dropout
- raw logits plus `BCEWithLogitsLoss`
- positive-class weighting for imbalanced labels
- AdamW with weight decay
- validation-loss scheduling via `ReduceLROnPlateau`
- gradient clipping
- early stopping with best-weight restore
- deterministic Python, NumPy, and PyTorch seeds
- optional CUDA automatic mixed precision
- exported `torch_model.pt` artefact with config, weights, scaler stats, feature columns, training summary, and history

## Demo Command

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

For a longer portfolio run, increase `--epochs`, `--patience`, and the hidden layer sizes. The early-stopping logic will still restore the best validation weights.

## Release Checks

```bash
python -m pytest -q
python -m compileall -q src tests
python -m market_ml_backtester.cli --help
```

`ruff` and `black` are configured as dev dependencies; install with:

```bash
python -m pip install -e ".[dev]"
```
