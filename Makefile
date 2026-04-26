.PHONY: install test lint format run-demo download-data walk-forward walk-forward-cuda

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	python -m ruff check src tests

format:
	python -m black src tests
	python -m ruff check src tests --fix

run-demo:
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

download-data:
	python -m market_ml_backtester.cli download \
		--start 2010-01-01 \
		--output-dir data/raw/yfinance

walk-forward:
	python -m market_ml_backtester.cli walk-forward \
		--data-dir data/raw/yfinance \
		--output-dir reports/experiments/walk_forward_v1 \
		--epochs 200 \
		--patience 40 \
		--batch-size 256 \
		--hidden-dims 512,256,128,64

walk-forward-cuda:
	python -m market_ml_backtester.cli walk-forward \
		--data-dir data/raw/yfinance \
		--output-dir reports/experiments/walk_forward_cuda_v1 \
		--device cuda \
		--epochs 2000 \
		--patience 150 \
		--batch-size 1024 \
		--hidden-dims 1024,512,256,128 \
		--learning-rate 0.0002
