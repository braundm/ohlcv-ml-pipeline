.PHONY: install test lint format run-demo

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
