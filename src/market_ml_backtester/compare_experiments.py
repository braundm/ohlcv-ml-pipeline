"""Compare saved experiment directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def compare_experiments(paths: list[str | Path], output: str | Path | None = None) -> pd.DataFrame:
    rows = []
    for path_like in paths:
        path = Path(path_like)
        metrics_path = path / "metrics.csv"
        if not metrics_path.exists():
            continue
        metrics = pd.read_csv(metrics_path)
        grouped = metrics.groupby("model").agg(
            avg_return=("test_total_return", "mean"),
            avg_delta=("test_benchmark_delta", "mean"),
            avg_sharpe=("test_sharpe_ratio", "mean"),
            worst_drawdown=("test_max_drawdown", "min"),
            folds=("fold", "nunique"),
        )
        for model, row in grouped.iterrows():
            rows.append({"experiment": str(path), "model": model, **row.to_dict()})

    result = pd.DataFrame(rows).sort_values("avg_sharpe", ascending=False)
    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".json":
            out.write_text(json.dumps(result.to_dict(orient="records"), indent=2))
        else:
            result.to_csv(out, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved walk-forward experiments.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = compare_experiments(args.paths, args.output)
    if result.empty:
        print("No metrics.csv files found.")
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
