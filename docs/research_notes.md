# Research Notes

This project is an experimental financial ML/backtesting pipeline. It is intentionally
small enough to read, but it now includes the pieces that matter for model evaluation:

- real multi-ticker OHLCV data through `yfinance`
- leakage-safe feature engineering
- expanding-window walk-forward validation
- validation-only threshold tuning
- simple non-ML benchmarks
- sklearn baselines
- PyTorch residual MLP
- experiment artefacts and HTML reports

## Real Data Universe

The default downloader uses 20 tickers:

- US: `SPY`, `QQQ`, `AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `META`, `JPM`, `XOM`
- GPW / Warsaw: `PKO.WA`, `PZU.WA`, `PKN.WA`, `CDR.WA`, `DNP.WA`, `KGH.WA`,
  `LPP.WA`, `PEO.WA`, `CPS.WA`, `MBK.WA`

Downloaded market data is local and ignored by git:

```bash
python -m market_ml_backtester.cli download --start 2010-01-01
```

## Walk-Forward Setup

The walk-forward runner creates expanding yearly folds. Example:

```text
train 2010-2015 | val 2016 | test 2017
train 2010-2016 | val 2017 | test 2018
train 2010-2017 | val 2018 | test 2019
```

The trading threshold is tuned on validation data only, then applied unchanged to the test year.

## Benchmarks

The comparison table includes:

- buy and hold
- always long with transaction cost
- random signal
- moving-average crossover
- logistic regression
- random forest
- PyTorch residual MLP

This makes it clear whether the neural network is adding value beyond simple alternatives.

## CUDA

The code supports:

```bash
--device cuda
```

but the machine must expose a working CUDA device. If `torch.cuda.is_available()` is false,
the model trains on CPU.
