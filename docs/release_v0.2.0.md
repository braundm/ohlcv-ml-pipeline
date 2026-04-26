# Release v0.2.0

This release turns the project into a broader market ML backtesting lab.

## Highlights

- Added multi-ticker walk-forward experiments with validation-only threshold tuning.
- Added real data download support through yfinance.
- Added benchmarks for buy-and-hold, always-long, random signal, moving-average crossover, logistic regression, random forest, and the PyTorch MLP.
- Added experiment comparison, saved PyTorch artifact reload, portfolio/reporting outputs, and richer HTML diagnostics.
- Improved PyTorch CUDA handling: `--device cuda` now fails early with a clear message when no CUDA-visible GPU is available.
- Aligned package metadata to version `0.2.0`.

## Verification

- `python -m pytest -q`
- `python -m compileall -q src tests`
- CPU smoke training run on the bundled synthetic OHLCV sample.
- CUDA smoke training confirmed on an NVIDIA GeForce RTX 4070 Laptop GPU after creating NVIDIA device nodes with `sudo nvidia-modprobe -c0 -u`; the training summary reported `device: cuda`.
