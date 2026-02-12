#!/usr/bin/env python3
"""
Plot gate readout accuracy from a true-gates results.json.

Creates bar charts for:
1) layerwise gate probes
2) cumulative gate probes

Example:
  python scripts/plot_gate_readout_layerwise.py \
    --json runs/resnet18_truegates_probes_cifar100_0902_em5/results.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot layerwise/cumulative gate readout accuracy")
    ap.add_argument("--json", required=True, help="Path to results.json")
    ap.add_argument(
        "--outdir",
        default=None,
        help="Output directory (default: same directory as results.json)",
    )
    ap.add_argument(
        "--checkpoint",
        default="latest",
        help="Checkpoint key in results['checkpoints'] (e.g. trainacc_100). Default: latest (highest threshold)",
    )
    ap.add_argument(
        "--gate-mode",
        default=None,
        help="Gate mode key under probes_gate_layerwise/cumulative (e.g. gates_cont_full, gates_bin_full). Default: gates_cont_full if present, else first available.",
    )
    ap.add_argument(
        "--metric",
        default="test_acc",
        choices=["test_acc", "train_acc", "test_error"],
        help="Which metric to plot",
    )
    return ap.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _threshold_from_ckpt_key(key: str) -> float:
    if "_" not in key:
        return -1.0
    tail = key.split("_")[-1]
    try:
        return float(tail) / 100.0
    except ValueError:
        return -1.0


def pick_checkpoint(data: Dict, checkpoint_arg: str) -> Tuple[str, Dict]:
    ckpts = data.get("checkpoints") or {}
    if not ckpts:
        raise ValueError("No checkpoints found in results.json")

    if checkpoint_arg != "latest":
        if checkpoint_arg not in ckpts:
            raise ValueError(f"Checkpoint '{checkpoint_arg}' not found. Available: {list(ckpts.keys())}")
        return checkpoint_arg, ckpts[checkpoint_arg]

    scored: List[Tuple[float, str]] = []
    for key in ckpts.keys():
        scored.append((_threshold_from_ckpt_key(key), key))
    scored.sort(key=lambda x: (x[0], x[1]))
    best_key = scored[-1][1]
    return best_key, ckpts[best_key]


def pick_gate_mode(ckpt: Dict, mode_arg: str | None) -> str:
    layerwise = ckpt.get("probes_gate_layerwise") or {}
    if not layerwise:
        raise ValueError("No 'probes_gate_layerwise' found at this checkpoint")

    if mode_arg is not None:
        if mode_arg not in layerwise:
            raise ValueError(f"Gate mode '{mode_arg}' not found. Available: {list(layerwise.keys())}")
        return mode_arg

    if "gates_cont_full" in layerwise:
        return "gates_cont_full"
    return next(iter(layerwise.keys()))


def _site_order_key(site_key: str) -> Tuple[int, int, int, str]:
    # "1.2" -> (2, 1, 2, "1.2"); "1.1+1.2+2.1" -> (3, 2, 1, key)
    parts = site_key.split("+")
    last = parts[-1]
    layer = 10**6
    block = 10**6
    if "." in last:
        a, b = last.split(".", 1)
        try:
            layer = int(a)
            block = int(b)
        except ValueError:
            pass
    return (len(parts), layer, block, site_key)


def extract_series(ckpt: Dict, mode: str, metric: str) -> Tuple[List[str], np.ndarray, List[str], np.ndarray]:
    layerwise = (ckpt.get("probes_gate_layerwise") or {}).get(mode) or {}
    cumulative = (ckpt.get("probes_gate_cumulative") or {}).get(mode) or {}

    if not layerwise:
        raise ValueError(f"No layerwise data for mode '{mode}'")
    if not cumulative:
        raise ValueError(f"No cumulative data for mode '{mode}'")

    lw_keys = sorted(layerwise.keys(), key=_site_order_key)
    cm_keys = sorted(cumulative.keys(), key=_site_order_key)

    lw_vals = np.array([float(layerwise[k].get(metric, np.nan)) for k in lw_keys], dtype=float)
    cm_vals = np.array([float(cumulative[k].get(metric, np.nan)) for k in cm_keys], dtype=float)
    return lw_keys, lw_vals, cm_keys, cm_vals


def _ylabel(metric: str) -> str:
    if metric == "test_acc":
        return "Test accuracy"
    if metric == "train_acc":
        return "Train accuracy"
    return "Test error"


def plot_layerwise_and_cumulative(
    layer_keys: List[str],
    layer_vals: np.ndarray,
    cum_keys: List[str],
    cum_vals: np.ndarray,
    out_path: Path,
    title_prefix: str,
    metric: str,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

    axes[0].bar(np.arange(len(layer_keys)), layer_vals, color="#1f77b4", alpha=0.9)
    axes[0].set_title(f"{title_prefix} | Layerwise")
    axes[0].set_ylabel(_ylabel(metric))
    axes[0].set_xticks(np.arange(len(layer_keys)))
    axes[0].set_xticklabels(layer_keys, rotation=35, ha="right")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(np.arange(len(cum_keys)), cum_vals, color="#ff7f0e", alpha=0.9)
    axes[1].set_title(f"{title_prefix} | Cumulative")
    axes[1].set_ylabel(_ylabel(metric))
    axes[1].set_xticks(np.arange(len(cum_keys)))
    axes[1].set_xticklabels(cum_keys, rotation=35, ha="right")
    axes[1].grid(axis="y", alpha=0.3)

    if metric in {"test_acc", "train_acc"}:
        axes[0].set_ylim(0.0, 1.0)
        axes[1].set_ylim(0.0, 1.0)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    json_path = Path(args.json).resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"results.json not found: {json_path}")

    outdir = Path(args.outdir).resolve() if args.outdir else json_path.parent
    os.makedirs(outdir, exist_ok=True)

    data = load_json(json_path)
    ckpt_key, ckpt = pick_checkpoint(data, args.checkpoint)
    mode = pick_gate_mode(ckpt, args.gate_mode)

    layer_keys, layer_vals, cum_keys, cum_vals = extract_series(ckpt, mode, args.metric)

    out_name = f"gate_readout_{mode}_{ckpt_key}_{args.metric}.png"
    out_path = outdir / out_name

    title = f"{json_path.name} | {ckpt_key} | {mode}"
    plot_layerwise_and_cumulative(
        layer_keys=layer_keys,
        layer_vals=layer_vals,
        cum_keys=cum_keys,
        cum_vals=cum_vals,
        out_path=out_path,
        title_prefix=title,
        metric=args.metric,
    )

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
