"""Tests for data loading and validation."""

import textwrap
from pathlib import Path

import pandas as pd
import pytest

from market_ml_backtester.data import load_ohlcv_csv


def _write_csv(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "test.csv"
    p.write_text(textwrap.dedent(content).strip())
    return p


VALID_CSV = """\
    date,open,high,low,close,volume
    2023-01-02,100,105,99,103,1000000
    2023-01-03,103,107,102,106,1100000
    2023-01-04,106,108,104,105,900000
"""


def test_load_valid_csv(tmp_path):
    p = _write_csv(tmp_path, VALID_CSV)
    df = load_ohlcv_csv(p)
    assert len(df) == 3
    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]


def test_sorted_ascending(tmp_path):
    # Provide data out of order — should be sorted after loading
    csv = """\
        date,open,high,low,close,volume
        2023-01-04,106,108,104,105,900000
        2023-01-02,100,105,99,103,1000000
        2023-01-03,103,107,102,106,1100000
    """
    p = _write_csv(tmp_path, csv)
    df = load_ohlcv_csv(p)
    assert list(df.index) == sorted(df.index)


def test_missing_column_raises(tmp_path):
    csv = "date,open,high,low,close\n2023-01-02,100,105,99,103\n"
    p = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_ohlcv_csv(p)


def test_negative_price_raises(tmp_path):
    csv = "date,open,high,low,close,volume\n2023-01-02,-1,105,99,103,1000\n"
    p = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="Non-positive"):
        load_ohlcv_csv(p)


def test_duplicate_dates_raises(tmp_path):
    csv = """\
        date,open,high,low,close,volume
        2023-01-02,100,105,99,103,1000000
        2023-01-02,101,106,100,104,1100000
    """
    p = _write_csv(tmp_path, csv)
    with pytest.raises(ValueError, match="Duplicate dates"):
        load_ohlcv_csv(p)


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_ohlcv_csv("/nonexistent/path/data.csv")
