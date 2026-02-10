#!/usr/bin/env python3
"""
Plot results from results_multilayer_cliff.json (created by gate_structure/0602_gateinj.py).

Usage:
  python scripts/plot_gate_cliff_results.py [--json PATH] [--outdir DIR]
"""

import argparse
import json
import os
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt
except ImportError:
    raise ImportError("matplotlib required. Install with: pip install matplotlib")

import numpy as np


def load_results(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


def plot_accuracy_cliff(results: dict, outdir: str):
    """Test accuracy vs swap fraction for trueW, optA_ridge, optC_trained per gate type."""
    fractions = results["fractions"]
    gate_types = results["gate_types"]
    baseline = results.get("baseline", {}).get("test_acc", None)

    n_gates = len(gate_types)
    fig, axes = plt.subplots(1, n_gates, figsize=(6 * n_gates, 5), squeeze=False)
    axes = axes[0]

    for ax, gate_type in zip(axes, gate_types):
        xs, y_true, y_A, y_C = [], [], [], []
        for f in fractions:
            pf = results["per_fraction"][str(f)]
            if gate_type not in pf:
                continue
            evals = pf[gate_type].get("evals", {})
            xs.append(f)
            y_true.append(evals.get("trueW", {}).get("test_acc", np.nan))
            y_A.append(evals.get("optA_ridge", {}).get("test_acc", np.nan))
            if "optC_trained" in evals:
                y_C.append(evals["optC_trained"].get("test_acc", np.nan))
            else:
                y_C.append(np.nan)

        ax.plot(xs, y_true, marker="o", label="trueW", linewidth=2, markersize=6)
        ax.plot(xs, y_A, marker="s", label="optA ridge", linewidth=2, markersize=6)
        if not all(np.isnan(y_C)):
            ax.plot(xs, y_C, marker="^", label="optC trained V", linewidth=2, markersize=6)
        if baseline is not None:
            ax.axhline(baseline, color="gray", linestyle="--", alpha=0.7, label="baseline")
        ax.set_xlabel("Swap fraction")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"{gate_type.capitalize()} gates")
        ax.legend()
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Gate intervention cliff: test accuracy vs swap fraction")
    plt.tight_layout()
    figpath = os.path.join(outdir, "cliff_accuracy.png")
    plt.savefig(figpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {figpath}")


def plot_edge_overlap(results: dict, outdir: str):
    """Edge overlap with original vs swap fraction (rewire mixing diagnostic)."""
    fractions = results["fractions"]
    gate_types = results["gate_types"]

    fig, axes = plt.subplots(1, len(gate_types), figsize=(6 * len(gate_types), 5), squeeze=False)
    axes = axes[0]

    for ax, gate_type in zip(axes, gate_types):
        xs, overlaps = [], []
        for f in fractions:
            pf = results["per_fraction"][str(f)]
            if gate_type not in pf:
                continue
            rw = pf[gate_type].get("rewire_stats_by_layer", {})
            # average overlap across layers (1-based keys)
            vals = []
            for k, v in rw.items():
                if isinstance(v, dict) and "edge_overlap_with_original" in v:
                    vals.append(v["edge_overlap_with_original"])
            xs.append(f)
            overlaps.append(np.mean(vals) if vals else np.nan)

        ax.plot(xs, overlaps, marker="o", linewidth=2, markersize=6)
        ax.set_xlabel("Swap fraction")
        ax.set_ylabel("Edge overlap with original")
        ax.set_title(f"{gate_type.capitalize()} gates")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Rewiring mixing: edge overlap with original vs fraction")
    plt.tight_layout()
    figpath = os.path.join(outdir, "edge_overlap.png")
    plt.savefig(figpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {figpath}")


def plot_gate_metrics(results: dict, outdir: str, layer: int = 1):
    """Gate metrics (entropy, within/between overlap, within_hamming) vs fraction."""
    fractions = results["fractions"]
    gate_types = results["gate_types"]
    metrics = ["entropy_bits", "within_overlap", "between_overlap", "within_hamming"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for mi, metric in enumerate(metrics):
        ax = axes[mi]
        for gate_type in gate_types:
            xs, ys = [], []
            for f in fractions:
                pf = results["per_fraction"][str(f)]
                if gate_type not in pf:
                    continue
                gm = pf[gate_type].get("gate_metrics_train_by_layer", {})
                v = gm.get(str(layer), {}).get(metric, np.nan)
                xs.append(f)
                ys.append(v)
            ax.plot(xs, ys, marker="o", label=gate_type, linewidth=2, markersize=5)
        ax.set_xlabel("Swap fraction")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Gate metrics (train, layer {layer}) vs swap fraction")
    plt.tight_layout()
    figpath = os.path.join(outdir, "gate_metrics.png")
    plt.savefig(figpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {figpath}")


def plot_train_vs_test(results: dict, outdir: str):
    """Train vs test accuracy for each evaluation type (scatter/cliff)."""
    fractions = results["fractions"]
    gate_types = results["gate_types"]
    eval_names = ["trueW", "optA_ridge", "optC_trained"]

    fig, axes = plt.subplots(1, len(gate_types), figsize=(6 * len(gate_types), 5), squeeze=False)
    axes = axes[0]

    for ax, gate_type in zip(axes, gate_types):
        for eval_name in eval_names:
            tr, te = [], []
            for f in fractions:
                pf = results["per_fraction"][str(f)]
                if gate_type not in pf:
                    continue
                ev = pf[gate_type].get("evals", {}).get(eval_name, {})
                if not ev:
                    continue
                tr.append(ev.get("train_acc", np.nan))
                te.append(ev.get("test_acc", np.nan))
            if tr and te:
                ax.plot(tr, te, marker="o", label=eval_name, linewidth=2, markersize=5)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("Train accuracy")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"{gate_type.capitalize()} gates")
        ax.legend()
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Train vs test accuracy across swap fractions")
    plt.tight_layout()
    figpath = os.path.join(outdir, "train_vs_test.png")
    plt.savefig(figpath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {figpath}")


def main():
    ap = argparse.ArgumentParser(description="Plot results_multilayer_cliff.json")
    ap.add_argument(
        "--json",
        type=str,
        default="/home/goring/path_kernel/runs/gate_bundle_multilayer_cliff3/results_multilayer_cliff.json",
        help="Path to results JSON",
    )
    ap.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory (default: same as JSON dir)",
    )
    ap.add_argument(
        "--metric-layer",
        type=int,
        default=1,
        help="Layer for gate metrics plot (1-based)",
    )
    ap.add_argument(
        "--no-metrics",
        action="store_true",
        help="Skip gate metrics plot",
    )
    ap.add_argument(
        "--no-train-test",
        action="store_true",
        help="Skip train vs test plot",
    )
    args = ap.parse_args()

    json_path = Path(args.json).resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"JSON not found: {json_path}")

    outdir = args.outdir or str(json_path.parent)
    os.makedirs(outdir, exist_ok=True)

    print(f"Loading: {json_path}")
    results = load_results(str(json_path))

    plot_accuracy_cliff(results, outdir)
    plot_edge_overlap(results, outdir)
    if not args.no_metrics:
        plot_gate_metrics(results, outdir, layer=args.metric_layer)
    if not args.no_train_test:
        plot_train_vs_test(results, outdir)

    print("Done.")


if __name__ == "__main__":
    main()
