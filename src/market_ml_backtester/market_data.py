"""Download real OHLCV market data for portfolio experiments."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_US_TICKERS = [
    "SPY",
    "QQQ",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "JPM",
    "XOM",
]

DEFAULT_PL_TICKERS = [
    "PKO.WA",
    "PZU.WA",
    "PKN.WA",
    "CDR.WA",
    "DNP.WA",
    "KGH.WA",
    "LPP.WA",
    "PEO.WA",
    "CPS.WA",
    "MBK.WA",
]

DEFAULT_TICKERS = DEFAULT_US_TICKERS + DEFAULT_PL_TICKERS


@dataclass(frozen=True)
class DownloadResult:
    ticker: str
    path: Path
    rows: int
    start: str
    end: str


def parse_tickers(value: str | None) -> list[str]:
    """Parse a comma-separated ticker list or return the built-in US+GPW universe."""
    if not value:
        return list(DEFAULT_TICKERS)
    tickers = [ticker.strip().upper() for ticker in value.split(",") if ticker.strip()]
    if not tickers:
        raise ValueError("Ticker list is empty.")
    return tickers


def download_yfinance_ohlcv(
    tickers: Iterable[str],
    output_dir: str | Path,
    start: str = "2010-01-01",
    end: str | None = None,
) -> list[DownloadResult]:
    """Download adjusted OHLCV candles from Yahoo Finance via yfinance.

    Files are written as one normalized CSV per ticker:
    date, open, high, low, close, volume, ticker.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - exercised by environment, not logic
        raise RuntimeError(
            "Missing optional dependency 'yfinance'. Install dev dependencies with "
            '`python -m pip install -e ".[dev]"`.'
        ) from exc

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    results: list[DownloadResult] = []
    for ticker in tickers:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        df = _normalise_yfinance_frame(df, ticker)
        if df.empty:
            continue

        path = output / f"{_safe_filename(ticker)}.csv"
        df.to_csv(path, index=False)
        results.append(
            DownloadResult(
                ticker=ticker,
                path=path,
                rows=len(df),
                start=str(df["date"].min().date()),
                end=str(df["date"].max().date()),
            )
        )

    if not results:
        raise RuntimeError("No market data was downloaded. Check ticker symbols and date range.")
    return results


def _normalise_yfinance_frame(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    out = df.reset_index().rename(columns=str.lower)
    if "date" not in out.columns and "datetime" in out.columns:
        out = out.rename(columns={"datetime": "date"})

    expected = ["date", "open", "high", "low", "close", "volume"]
    missing = [col for col in expected if col not in out.columns]
    if missing:
        raise ValueError(f"{ticker}: missing columns from yfinance response: {missing}")

    out = out.loc[:, expected].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    out["ticker"] = ticker
    out = out.dropna(subset=["open", "high", "low", "close", "volume"])
    out = out[out["volume"] > 0]
    out = out.sort_values("date")
    return out


def _safe_filename(ticker: str) -> str:
    return ticker.replace(".", "_").replace("/", "_")
