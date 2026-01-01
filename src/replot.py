#!/usr/bin/env python
"""Regenerate plots from a run directory's metrics.csv file."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from src.utils.plots import plot_run_timeseries


def load_metrics_csv(csv_path: Path) -> List[Dict[str, float]]:
    """Load metrics from CSV file, converting values to float (handles 'nan')."""
    metrics = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metrics.append({k: float(v) for k, v in row.items()})
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Regenerate plots from metrics.csv")
    p.add_argument("run_dir", type=str, help="Path to run directory containing metrics.csv")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    csv_path = run_dir / "metrics.csv"
    plots_dir = run_dir / "plots"

    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        return

    print(f"Loading metrics from {csv_path}...")
    metrics = load_metrics_csv(csv_path)
    print(f"Loaded {len(metrics)} rows")

    print(f"Generating plots in {plots_dir}...")
    plot_run_timeseries(metrics, plots_dir)
    print("Done!")


if __name__ == "__main__":
    main()

