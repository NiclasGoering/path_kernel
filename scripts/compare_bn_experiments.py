#!/usr/bin/env python3
"""
Compare BatchNorm vs No-BatchNorm experiments side by side.

Usage:
    python scripts/compare_bn_experiments.py \
        --bn_path runs/cifar10_resnet18/20251221_232641_seed0_bn1_wd0.0005 \
        --no_bn_path runs/cifar10_resnet18/20251221_xxxxxx_seed0_bn0_wd0.0005 \
        --out_dir comparisons/bn_vs_nobn
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


# Style configuration
BN_STYLE = {
    "color": "#2196F3",  # Blue
    "linestyle": "-",    # Solid
    "marker": "o",
    "markersize": 4,
    "linewidth": 2,
    "alpha": 0.9,
}

NO_BN_STYLE = {
    "color": "#FF5722",  # Orange-red
    "linestyle": "--",   # Dashed
    "marker": "s",
    "markersize": 4,
    "linewidth": 2,
    "alpha": 0.9,
}

# For per-layer plots, use colormaps with different styles
BN_CMAP = plt.cm.Blues
NO_BN_CMAP = plt.cm.Oranges


def load_metrics(metrics_path: Path) -> List[Dict[str, float]]:
    """Load metrics from CSV file."""
    metrics = []
    with open(metrics_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metrics.append({k: float(v) if v != "" else float("nan") for k, v in row.items()})
    return metrics


def filter_valid(xs: List[float], ys: List[float]) -> Tuple[List[float], List[float]]:
    """Filter out NaN values from paired data."""
    valid = [(x, y) for x, y in zip(xs, ys) if not (math.isnan(y) if isinstance(y, float) else False)]
    if not valid:
        return [], []
    return zip(*valid)


def plot_comparison(
    xs_bn: List[float],
    xs_no_bn: List[float],
    series_bn: Dict[str, List[float]],
    series_no_bn: Dict[str, List[float]],
    title: str,
    xlabel: str,
    ylabel: str,
    outpath: Path,
    use_colormap: bool = False,
    log_y: bool = False,
) -> None:
    """Plot comparison between BN and no-BN experiments."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if use_colormap and len(series_bn) > 1:
        # Per-layer plots: use colormaps
        n_layers = len(series_bn)
        bn_colors = [BN_CMAP(0.3 + 0.7 * i / max(1, n_layers - 1)) for i in range(n_layers)]
        no_bn_colors = [NO_BN_CMAP(0.3 + 0.7 * i / max(1, n_layers - 1)) for i in range(n_layers)]
        
        for idx, (name, ys) in enumerate(series_bn.items()):
            valid_xs, valid_ys = filter_valid(xs_bn, ys)
            if valid_xs:
                ax.plot(valid_xs, valid_ys, label=f"BN {name}", 
                        color=bn_colors[idx], linestyle="-", linewidth=1.5, alpha=0.8,
                        marker='.' if len(valid_xs) < 50 else None, markersize=3)
        
        for idx, (name, ys) in enumerate(series_no_bn.items()):
            valid_xs, valid_ys = filter_valid(xs_no_bn, ys)
            if valid_xs:
                ax.plot(valid_xs, valid_ys, label=f"NoBN {name}",
                        color=no_bn_colors[idx], linestyle="--", linewidth=1.5, alpha=0.8,
                        marker='.' if len(valid_xs) < 50 else None, markersize=3)
    else:
        # Regular plots: use distinct styles
        for name, ys in series_bn.items():
            valid_xs, valid_ys = filter_valid(xs_bn, ys)
            if valid_xs:
                ax.plot(valid_xs, valid_ys, label=f"BN: {name}",
                        color=BN_STYLE["color"], linestyle=BN_STYLE["linestyle"],
                        linewidth=BN_STYLE["linewidth"], alpha=BN_STYLE["alpha"],
                        marker=BN_STYLE["marker"] if len(valid_xs) < 50 else None,
                        markersize=BN_STYLE["markersize"])
        
        for name, ys in series_no_bn.items():
            valid_xs, valid_ys = filter_valid(xs_no_bn, ys)
            if valid_xs:
                ax.plot(valid_xs, valid_ys, label=f"NoBN: {name}",
                        color=NO_BN_STYLE["color"], linestyle=NO_BN_STYLE["linestyle"],
                        linewidth=NO_BN_STYLE["linewidth"], alpha=NO_BN_STYLE["alpha"],
                        marker=NO_BN_STYLE["marker"] if len(valid_xs) < 50 else None,
                        markersize=NO_BN_STYLE["markersize"])
    
    if log_y:
        ax.set_yscale("log")
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc='best', fontsize=7, ncol=2 if use_colormap else 1)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=180, bbox_inches='tight')
    plt.close()


def plot_comparison_multi_metric(
    xs_bn: List[float],
    xs_no_bn: List[float],
    series_bn: Dict[str, List[float]],
    series_no_bn: Dict[str, List[float]],
    title: str,
    xlabel: str,
    ylabel: str,
    outpath: Path,
) -> None:
    """Plot comparison for multiple metrics (like train_acc and test_acc)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Different colors for different metrics, same style distinction for BN vs NoBN
    metric_colors_bn = ["#1976D2", "#64B5F6"]    # Blues
    metric_colors_no_bn = ["#E64A19", "#FF8A65"]  # Oranges
    
    for idx, (name, ys) in enumerate(series_bn.items()):
        valid_xs, valid_ys = filter_valid(xs_bn, ys)
        if valid_xs:
            color = metric_colors_bn[idx % len(metric_colors_bn)]
            ax.plot(valid_xs, valid_ys, label=f"BN: {name}",
                    color=color, linestyle="-", linewidth=2, alpha=0.9,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
    
    for idx, (name, ys) in enumerate(series_no_bn.items()):
        valid_xs, valid_ys = filter_valid(xs_no_bn, ys)
        if valid_xs:
            color = metric_colors_no_bn[idx % len(metric_colors_no_bn)]
            ax.plot(valid_xs, valid_ys, label=f"NoBN: {name}",
                    color=color, linestyle="--", linewidth=2, alpha=0.9,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=180, bbox_inches='tight')
    plt.close()


def compare_experiments(bn_path: Path, no_bn_path: Path, out_dir: Path) -> None:
    """Generate comparison plots for BN vs no-BN experiments."""
    
    # Load metrics
    bn_metrics = load_metrics(bn_path / "metrics.csv")
    no_bn_metrics = load_metrics(no_bn_path / "metrics.csv")
    
    if not bn_metrics or not no_bn_metrics:
        print("Error: Empty metrics files")
        return
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    xs_bn = [m["epoch"] for m in bn_metrics]
    xs_no_bn = [m["epoch"] for m in no_bn_metrics]
    
    print(f"BN experiment: {len(bn_metrics)} epochs")
    print(f"No-BN experiment: {len(no_bn_metrics)} epochs")
    print(f"Output directory: {out_dir}")
    print()
    
    # ===== ACCURACY =====
    if "train_acc" in bn_metrics[0] and "train_acc" in no_bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"train_acc": [m.get("train_acc", float("nan")) for m in bn_metrics],
             "test_acc": [m.get("test_acc", float("nan")) for m in bn_metrics]},
            {"train_acc": [m.get("train_acc", float("nan")) for m in no_bn_metrics],
             "test_acc": [m.get("test_acc", float("nan")) for m in no_bn_metrics]},
            "Accuracy: BatchNorm vs No-BatchNorm", "epoch", "accuracy",
            out_dir / "accuracy_comparison.png"
        )
        print("✓ accuracy_comparison.png")
    
    # ===== LOSS =====
    if "train_loss" in bn_metrics[0] and "train_loss" in no_bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"train_loss": [m.get("train_loss", float("nan")) for m in bn_metrics],
             "test_loss": [m.get("test_loss", float("nan")) for m in bn_metrics]},
            {"train_loss": [m.get("train_loss", float("nan")) for m in no_bn_metrics],
             "test_loss": [m.get("test_loss", float("nan")) for m in no_bn_metrics]},
            "Loss: BatchNorm vs No-BatchNorm", "epoch", "loss",
            out_dir / "loss_comparison.png"
        )
        print("✓ loss_comparison.png")
    
    # ===== STABILITY (Full Path) =====
    if "S_train" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"S_train": [m.get("S_train", float("nan")) for m in bn_metrics],
             "S_test": [m.get("S_test", float("nan")) for m in bn_metrics]},
            {"S_train": [m.get("S_train", float("nan")) for m in no_bn_metrics],
             "S_test": [m.get("S_test", float("nan")) for m in no_bn_metrics]},
            "Full Path Stability: BN vs No-BN", "epoch", "stability",
            out_dir / "stability_comparison.png"
        )
        print("✓ stability_comparison.png")
    
    # ===== STABILITY PER-LAYER =====
    if "S_train_perlayer" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"S_train_perlayer": [m.get("S_train_perlayer", float("nan")) for m in bn_metrics],
             "S_test_perlayer": [m.get("S_test_perlayer", float("nan")) for m in bn_metrics]},
            {"S_train_perlayer": [m.get("S_train_perlayer", float("nan")) for m in no_bn_metrics],
             "S_test_perlayer": [m.get("S_test_perlayer", float("nan")) for m in no_bn_metrics]},
            "Per-Layer Stability (geo mean): BN vs No-BN", "epoch", "stability^(1/L)",
            out_dir / "stability_perlayer_comparison.png"
        )
        print("✓ stability_perlayer_comparison.png")
    
    # ===== GATE STABILITY =====
    if "G_S_train" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_S_train": [m.get("G_S_train", float("nan")) for m in bn_metrics],
             "G_S_test": [m.get("G_S_test", float("nan")) for m in bn_metrics]},
            {"G_S_train": [m.get("G_S_train", float("nan")) for m in no_bn_metrics],
             "G_S_test": [m.get("G_S_test", float("nan")) for m in no_bn_metrics]},
            "Gate Stability: BN vs No-BN", "epoch", "stability",
            out_dir / "gate_stability_comparison.png"
        )
        print("✓ gate_stability_comparison.png")
    
    # ===== GATE STABILITY PER-LAYER =====
    if "G_S_train_perlayer" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_S_train_perlayer": [m.get("G_S_train_perlayer", float("nan")) for m in bn_metrics],
             "G_S_test_perlayer": [m.get("G_S_test_perlayer", float("nan")) for m in bn_metrics]},
            {"G_S_train_perlayer": [m.get("G_S_train_perlayer", float("nan")) for m in no_bn_metrics],
             "G_S_test_perlayer": [m.get("G_S_test_perlayer", float("nan")) for m in no_bn_metrics]},
            "Gate Per-Layer Stability (geo mean): BN vs No-BN", "epoch", "stability^(1/L)",
            out_dir / "gate_stability_perlayer_comparison.png"
        )
        print("✓ gate_stability_perlayer_comparison.png")
    
    # ===== GEOMETRIC GATE STABILITY =====
    if "G_S_geo_train" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_S_geo_train": [m.get("G_S_geo_train", float("nan")) for m in bn_metrics],
             "G_S_geo_test": [m.get("G_S_geo_test", float("nan")) for m in bn_metrics]},
            {"G_S_geo_train": [m.get("G_S_geo_train", float("nan")) for m in no_bn_metrics],
             "G_S_geo_test": [m.get("G_S_geo_test", float("nan")) for m in no_bn_metrics]},
            "Geometric Gate Stability (depth-normalized): BN vs No-BN", "epoch", "stability (geo mean)",
            out_dir / "gate_stability_geo_comparison.png"
        )
        print("✓ gate_stability_geo_comparison.png")
    
    # ===== GEOMETRIC GATE STABILITY GAP =====
    if "G_S_geo_gap" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"G_S_geo_gap": [m.get("G_S_geo_gap", float("nan")) for m in bn_metrics]},
            {"G_S_geo_gap": [m.get("G_S_geo_gap", float("nan")) for m in no_bn_metrics]},
            "Geometric Gate Stability Gap (train - test): BN vs No-BN", "epoch", "gap",
            out_dir / "gate_stability_geo_gap_comparison.png"
        )
        print("✓ gate_stability_geo_gap_comparison.png")
    
    # ===== GEOMETRIC GATE STABILITY POSITIVE VS NEGATIVE PAIRS =====
    if "G_S_geo_pos_train" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_S_geo_pos_train": [m.get("G_S_geo_pos_train", float("nan")) for m in bn_metrics],
             "G_S_geo_neg_train": [m.get("G_S_geo_neg_train", float("nan")) for m in bn_metrics],
             "G_S_geo_gap_train": [m.get("G_S_geo_gap_train", float("nan")) for m in bn_metrics]},
            {"G_S_geo_pos_train": [m.get("G_S_geo_pos_train", float("nan")) for m in no_bn_metrics],
             "G_S_geo_neg_train": [m.get("G_S_geo_neg_train", float("nan")) for m in no_bn_metrics],
             "G_S_geo_gap_train": [m.get("G_S_geo_gap_train", float("nan")) for m in no_bn_metrics]},
            "Geometric Gate Stability: Positive vs Negative Pairs (train): BN vs No-BN", "epoch", "stability",
            out_dir / "gate_stability_geo_pos_neg_train_comparison.png"
        )
        print("✓ gate_stability_geo_pos_neg_train_comparison.png")
    
    if "G_S_geo_pos_test" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_S_geo_pos_test": [m.get("G_S_geo_pos_test", float("nan")) for m in bn_metrics],
             "G_S_geo_neg_test": [m.get("G_S_geo_neg_test", float("nan")) for m in bn_metrics],
             "G_S_geo_gap_test": [m.get("G_S_geo_gap_test", float("nan")) for m in bn_metrics]},
            {"G_S_geo_pos_test": [m.get("G_S_geo_pos_test", float("nan")) for m in no_bn_metrics],
             "G_S_geo_neg_test": [m.get("G_S_geo_neg_test", float("nan")) for m in no_bn_metrics],
             "G_S_geo_gap_test": [m.get("G_S_geo_gap_test", float("nan")) for m in no_bn_metrics]},
            "Geometric Gate Stability: Positive vs Negative Pairs (test): BN vs No-BN", "epoch", "stability",
            out_dir / "gate_stability_geo_pos_neg_test_comparison.png"
        )
        print("✓ gate_stability_geo_pos_neg_test_comparison.png")
    
    # ===== VELOCITY (Full Path) =====
    if "V_cka" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"V_cka": [m.get("V_cka", float("nan")) for m in bn_metrics]},
            {"V_cka": [m.get("V_cka", float("nan")) for m in no_bn_metrics]},
            "Full Path Kernel Velocity: BN vs No-BN", "epoch", "velocity (CKA)",
            out_dir / "velocity_comparison.png"
        )
        print("✓ velocity_comparison.png")
    
    # ===== GATE VELOCITY =====
    if "G_V_cka" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_V_cka": [m.get("G_V_cka", float("nan")) for m in bn_metrics]},
            {"G_V_cka": [m.get("G_V_cka", float("nan")) for m in no_bn_metrics]},
            "Gate Velocity: BN vs No-BN", "epoch", "velocity (CKA)",
            out_dir / "gate_velocity_comparison.png"
        )
        print("✓ gate_velocity_comparison.png")
    
    # ===== HIDDEN VELOCITY =====
    if "H_V_cka" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"H_V_cka": [m.get("H_V_cka", float("nan")) for m in bn_metrics]},
            {"H_V_cka": [m.get("H_V_cka", float("nan")) for m in no_bn_metrics]},
            "Hidden Gram Velocity: BN vs No-BN", "epoch", "velocity (CKA)",
            out_dir / "hidden_velocity_comparison.png"
        )
        print("✓ hidden_velocity_comparison.png")
    
    # ===== KERNEL RANKS =====
    if "path_rank" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"path_rank": [m.get("path_rank", float("nan")) for m in bn_metrics],
             "path_effective_rank": [m.get("path_effective_rank", float("nan")) for m in bn_metrics]},
            {"path_rank": [m.get("path_rank", float("nan")) for m in no_bn_metrics],
             "path_effective_rank": [m.get("path_effective_rank", float("nan")) for m in no_bn_metrics]},
            "Path Kernel Ranks: BN vs No-BN", "epoch", "rank",
            out_dir / "ranks_comparison.png"
        )
        print("✓ ranks_comparison.png")
    
    # ===== GATE RANKS =====
    if "gate_rank" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"gate_rank": [m.get("gate_rank", float("nan")) for m in bn_metrics],
             "gate_effective_rank": [m.get("gate_effective_rank", float("nan")) for m in bn_metrics]},
            {"gate_rank": [m.get("gate_rank", float("nan")) for m in no_bn_metrics],
             "gate_effective_rank": [m.get("gate_effective_rank", float("nan")) for m in no_bn_metrics]},
            "Gate Kernel Ranks: BN vs No-BN", "epoch", "rank",
            out_dir / "gate_ranks_comparison.png"
        )
        print("✓ gate_ranks_comparison.png")
    
    # ===== GATE GEO RANKS (geometric mean - more interpretable for deep nets) =====
    if "gate_geo_rank" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"gate_geo_rank": [m.get("gate_geo_rank", float("nan")) for m in bn_metrics],
             "gate_geo_effective_rank": [m.get("gate_geo_effective_rank", float("nan")) for m in bn_metrics]},
            {"gate_geo_rank": [m.get("gate_geo_rank", float("nan")) for m in no_bn_metrics],
             "gate_geo_effective_rank": [m.get("gate_geo_effective_rank", float("nan")) for m in no_bn_metrics]},
            "Gate Geo Ranks (geo mean): BN vs No-BN", "epoch", "rank",
            out_dir / "gate_geo_ranks_comparison.png"
        )
        print("✓ gate_geo_ranks_comparison.png")
    
    # ===== HIDDEN RANKS =====
    if "hidden_rank" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"hidden_rank": [m.get("hidden_rank", float("nan")) for m in bn_metrics],
             "hidden_effective_rank": [m.get("hidden_effective_rank", float("nan")) for m in bn_metrics]},
            {"hidden_rank": [m.get("hidden_rank", float("nan")) for m in no_bn_metrics],
             "hidden_effective_rank": [m.get("hidden_effective_rank", float("nan")) for m in no_bn_metrics]},
            "Hidden Gram Ranks: BN vs No-BN", "epoch", "rank",
            out_dir / "hidden_ranks_comparison.png"
        )
        print("✓ hidden_ranks_comparison.png")
    
    # ===== GATE KTA =====
    if "G_KTA_train" in bn_metrics[0]:
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"G_KTA_train": [m.get("G_KTA_train", float("nan")) for m in bn_metrics],
             "G_KTA_test": [m.get("G_KTA_test", float("nan")) for m in bn_metrics]},
            {"G_KTA_train": [m.get("G_KTA_train", float("nan")) for m in no_bn_metrics],
             "G_KTA_test": [m.get("G_KTA_test", float("nan")) for m in no_bn_metrics]},
            "Gate Kernel Target Alignment: BN vs No-BN", "epoch", "KTA",
            out_dir / "gate_kta_comparison.png"
        )
        print("✓ gate_kta_comparison.png")
    
    # ===== ODE BOTTLENECK =====
    if "ode_bottleneck" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_bottleneck": [m.get("ode_bottleneck", float("nan")) for m in bn_metrics]},
            {"ode_bottleneck": [m.get("ode_bottleneck", float("nan")) for m in no_bn_metrics]},
            "ODE Bottleneck (β): BN vs No-BN", "epoch", "β",
            out_dir / "ode_bottleneck_comparison.png"
        )
        print("✓ ode_bottleneck_comparison.png")
    
    # ===== ODE BOTTLENECK CENTERED =====
    if "ode_bottleneck_cent" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_bottleneck_cent": [m.get("ode_bottleneck_cent", float("nan")) for m in bn_metrics]},
            {"ode_bottleneck_cent": [m.get("ode_bottleneck_cent", float("nan")) for m in no_bn_metrics]},
            "ODE Bottleneck Centered (β_cent): BN vs No-BN", "epoch", "β_cent",
            out_dir / "ode_bottleneck_cent_comparison.png"
        )
        print("✓ ode_bottleneck_cent_comparison.png")
    
    # ===== ODE BOTTLENECK OFF-DIAGONAL =====
    if "ode_bottleneck_off" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_bottleneck_off": [m.get("ode_bottleneck_off", float("nan")) for m in bn_metrics]},
            {"ode_bottleneck_off": [m.get("ode_bottleneck_off", float("nan")) for m in no_bn_metrics]},
            "ODE Bottleneck Off-Diagonal (β_off): BN vs No-BN", "epoch", "β_off",
            out_dir / "ode_bottleneck_off_comparison.png"
        )
        print("✓ ode_bottleneck_off_comparison.png")
    
    # ===== ODE BOTTLENECK NORMALIZED =====
    if "ode_bottleneck_norm" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_bottleneck_norm": [m.get("ode_bottleneck_norm", float("nan")) for m in bn_metrics]},
            {"ode_bottleneck_norm": [m.get("ode_bottleneck_norm", float("nan")) for m in no_bn_metrics]},
            "ODE Bottleneck Normalized (β_norm): BN vs No-BN", "epoch", "β_norm",
            out_dir / "ode_bottleneck_norm_comparison.png"
        )
        print("✓ ode_bottleneck_norm_comparison.png")
    
    # ===== ODE REMAINDER (CHAOS) =====
    if "ode_remainder" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_remainder": [m.get("ode_remainder", float("nan")) for m in bn_metrics]},
            {"ode_remainder": [m.get("ode_remainder", float("nan")) for m in no_bn_metrics]},
            "ODE Remainder/Chaos (ρ): BN vs No-BN", "epoch", "ρ",
            out_dir / "ode_remainder_comparison.png"
        )
        print("✓ ode_remainder_comparison.png")
    
    # ===== ODE COHERENCE =====
    if "ode_coherence" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_coherence": [m.get("ode_coherence", float("nan")) for m in bn_metrics]},
            {"ode_coherence": [m.get("ode_coherence", float("nan")) for m in no_bn_metrics]},
            "ODE Coherence (γ): BN vs No-BN", "epoch", "γ",
            out_dir / "ode_coherence_comparison.png"
        )
        print("✓ ode_coherence_comparison.png")
    
    # ===== ODE COHERENCE CORR =====
    if "ode_coherence_corr" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_coherence_corr": [m.get("ode_coherence_corr", float("nan")) for m in bn_metrics]},
            {"ode_coherence_corr": [m.get("ode_coherence_corr", float("nan")) for m in no_bn_metrics]},
            "ODE Coherence Correlation (γ_corr): BN vs No-BN", "epoch", "γ_corr",
            out_dir / "ode_coherence_corr_comparison.png"
        )
        print("✓ ode_coherence_corr_comparison.png")
    
    # ===== ODE MOBILITY =====
    if "ode_mobility_mean" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_mobility_mean": [m.get("ode_mobility_mean", float("nan")) for m in bn_metrics]},
            {"ode_mobility_mean": [m.get("ode_mobility_mean", float("nan")) for m in no_bn_metrics]},
            "ODE Mobility (μ_mean): BN vs No-BN", "epoch", "μ_mean",
            out_dir / "ode_mobility_mean_comparison.png",
            log_y=True
        )
        print("✓ ode_mobility_mean_comparison.png")
    
    # ===== ODE DELTA NORM =====
    if "ode_delta_norm" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_delta_norm": [m.get("ode_delta_norm", float("nan")) for m in bn_metrics]},
            {"ode_delta_norm": [m.get("ode_delta_norm", float("nan")) for m in no_bn_metrics]},
            "ODE Delta Norm (||ΔK^G||_F): BN vs No-BN", "epoch", "||ΔK^G||_F",
            out_dir / "ode_delta_norm_comparison.png",
            log_y=True
        )
        print("✓ ode_delta_norm_comparison.png")
    
    # ===== ODE SECOND ORDER FRACTION =====
    if "ode_second_order_frac" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"ode_second_order_frac": [m.get("ode_second_order_frac", float("nan")) for m in bn_metrics]},
            {"ode_second_order_frac": [m.get("ode_second_order_frac", float("nan")) for m in no_bn_metrics]},
            "ODE Second-Order Fraction: BN vs No-BN", "epoch", "fraction",
            out_dir / "ode_second_order_frac_comparison.png"
        )
        print("✓ ode_second_order_frac_comparison.png")
    
    # ===== ODE CHAOS VS COHERENCE COMBINED =====
    if "ode_remainder" in bn_metrics[0] and "ode_coherence" in bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Style without marker keys (we set marker dynamically based on data length)
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: Remainder
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("ode_remainder", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker, 
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("ode_remainder", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("ODE Remainder (ρ)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("ρ")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Coherence
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("ode_coherence", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("ode_coherence", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("ODE Coherence (γ)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("γ")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("ODE Chaos vs Coherence: BN vs No-BN", fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "ode_chaos_coherence_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ ode_chaos_coherence_comparison.png")
    
    # ===== ODE CONTRIBUTION PER LAYER =====
    ode_contribution_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_contribution_")])
    ode_contribution_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_contribution_")])
    if ode_contribution_keys_bn and ode_contribution_keys_no_bn:
        bn_series = {}
        for key in ode_contribution_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_contribution_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Layer Contribution (c_l): BN vs No-BN", "epoch", "c_l",
            out_dir / "ode_contribution_comparison.png",
            use_colormap=True
        )
        print("✓ ode_contribution_comparison.png")
    
    # ===== ODE CONTEXT NORM PER LAYER =====
    ode_context_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_context_norm_") and not k.endswith("_cent") and not k.endswith("_off")])
    ode_context_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_context_norm_") and not k.endswith("_cent") and not k.endswith("_off")])
    if ode_context_keys_bn and ode_context_keys_no_bn:
        bn_series = {}
        for key in ode_context_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_context_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Context Norm (||C_l||_F): BN vs No-BN", "epoch", "||C_l||_F",
            out_dir / "ode_context_norm_comparison.png",
            use_colormap=True
        )
        print("✓ ode_context_norm_comparison.png")
    
    # ===== ODE CONTEXT NORM CENTERED PER LAYER =====
    ode_context_cent_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_context_norm_cent_")])
    ode_context_cent_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_context_norm_cent_")])
    if ode_context_cent_keys_bn and ode_context_cent_keys_no_bn:
        bn_series = {}
        for key in ode_context_cent_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_context_cent_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Centered Context Norm (||HC_lH||_F): BN vs No-BN", "epoch", "||HC_lH||_F",
            out_dir / "ode_context_norm_cent_comparison.png",
            use_colormap=True
        )
        print("✓ ode_context_norm_cent_comparison.png")
    
    # ===== ODE CONTEXT NORM OFF-DIAGONAL PER LAYER =====
    ode_context_off_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_context_norm_off_")])
    ode_context_off_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_context_norm_off_")])
    if ode_context_off_keys_bn and ode_context_off_keys_no_bn:
        bn_series = {}
        for key in ode_context_off_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_context_off_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Off-Diagonal Context Norm (||C_l - diag(C_l)||_F): BN vs No-BN", "epoch", "||C_l - diag||_F",
            out_dir / "ode_context_norm_off_comparison.png",
            use_colormap=True
        )
        print("✓ ode_context_norm_off_comparison.png")
    
    # ===== ODE CONTEXT ENERGY PER LAYER =====
    ode_energy_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_context_energy_")])
    ode_energy_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_context_energy_")])
    if ode_energy_keys_bn and ode_energy_keys_no_bn:
        bn_series = {}
        for key in ode_energy_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_energy_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Context Energy (E_l = tr(C_l^c)/(N-1)): BN vs No-BN", "epoch", "E_l",
            out_dir / "ode_context_energy_comparison.png",
            use_colormap=True
        )
        print("✓ ode_context_energy_comparison.png")
    
    # ===== ODE CONTEXT CONCENTRATION PER LAYER =====
    ode_concentration_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_context_concentration_")])
    ode_concentration_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_context_concentration_")])
    if ode_concentration_keys_bn and ode_concentration_keys_no_bn:
        bn_series = {}
        for key in ode_concentration_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_concentration_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Context Concentration (Q_l = λ_max/tr): BN vs No-BN", "epoch", "Q_l",
            out_dir / "ode_context_concentration_comparison.png",
            use_colormap=True
        )
        print("✓ ode_context_concentration_comparison.png")
    
    # ===== ODE BOTTLENECK NORM PER LAYER =====
    ode_bottleneck_norm_keys_bn = sorted([k for k in bn_metrics[0].keys() if k.startswith("ode_bottleneck_norm_") and k != "ode_bottleneck_norm"])
    ode_bottleneck_norm_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() if k.startswith("ode_bottleneck_norm_") and k != "ode_bottleneck_norm"])
    if ode_bottleneck_norm_keys_bn and ode_bottleneck_norm_keys_no_bn:
        bn_series = {}
        for key in ode_bottleneck_norm_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_bottleneck_norm_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Normalized Bottleneck per Layer (β_norm_l = E_l × Q_l): BN vs No-BN", "epoch", "β_norm_l",
            out_dir / "ode_bottleneck_norm_per_layer_comparison.png",
            use_colormap=True
        )
        print("✓ ode_bottleneck_norm_per_layer_comparison.png")
    
    # ===== ODE MOBILITY PER LAYER =====
    ode_mobility_keys_bn = sorted([k for k in bn_metrics[0].keys() 
                                    if k.startswith("ode_mobility_") and k not in ["ode_mobility_mean", "ode_mobility_max"]])
    ode_mobility_keys_no_bn = sorted([k for k in no_bn_metrics[0].keys() 
                                       if k.startswith("ode_mobility_") and k not in ["ode_mobility_mean", "ode_mobility_max"]])
    if ode_mobility_keys_bn and ode_mobility_keys_no_bn:
        bn_series = {}
        for key in ode_mobility_keys_bn:
            layer_num = key.split("_")[-1]
            bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in bn_metrics]
        
        no_bn_series = {}
        for key in ode_mobility_keys_no_bn:
            layer_num = key.split("_")[-1]
            no_bn_series[f"L{layer_num}"] = [m.get(key, float("nan")) for m in no_bn_metrics]
        
        plot_comparison(
            xs_bn, xs_no_bn,
            bn_series, no_bn_series,
            "ODE Mobility (μ_l) per layer: BN vs No-BN", "epoch", "μ_l",
            out_dir / "ode_mobility_comparison.png",
            use_colormap=True
        )
        print("✓ ode_mobility_comparison.png")
    
    # ===== GEN ERROR PROXY =====
    if "gen_error_proxy" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"gen_error_proxy": [m.get("gen_error_proxy", float("nan")) for m in bn_metrics]},
            {"gen_error_proxy": [m.get("gen_error_proxy", float("nan")) for m in no_bn_metrics]},
            "Generalization Error Proxy: BN vs No-BN", "epoch", "gen_error_proxy",
            out_dir / "gen_error_proxy_comparison.png",
            log_y=True
        )
        print("✓ gen_error_proxy_comparison.png")
    
    # ===== GATE FLIP METRICS =====
    if "gate_flips_total" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"gate_flips_total": [m.get("gate_flips_total", float("nan")) for m in bn_metrics]},
            {"gate_flips_total": [m.get("gate_flips_total", float("nan")) for m in no_bn_metrics]},
            "Total Gate Flips: BN vs No-BN", "epoch", "total flips",
            out_dir / "gate_flips_total_comparison.png"
        )
        print("✓ gate_flips_total_comparison.png")
    
    if "gate_flips_per_sample" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"gate_flips_per_sample": [m.get("gate_flips_per_sample", float("nan")) for m in bn_metrics]},
            {"gate_flips_per_sample": [m.get("gate_flips_per_sample", float("nan")) for m in no_bn_metrics]},
            "Gate Flips per Sample: BN vs No-BN", "epoch", "flips/sample",
            out_dir / "gate_flips_per_sample_comparison.png"
        )
        print("✓ gate_flips_per_sample_comparison.png")
    
    if "gate_flip_rate" in bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"gate_flip_rate": [m.get("gate_flip_rate", float("nan")) for m in bn_metrics]},
            {"gate_flip_rate": [m.get("gate_flip_rate", float("nan")) for m in no_bn_metrics]},
            "Gate Flip Rate: BN vs No-BN", "epoch", "flip rate",
            out_dir / "gate_flip_rate_comparison.png"
        )
        print("✓ gate_flip_rate_comparison.png")
    
    # ===== HIGHER-ORDER DECOMPOSITION METRICS =====
    if "ho_rho_1" in bn_metrics[0]:
        # Decomposition magnitudes (ρ₁, ρ₂, ρ_higher) - can exceed 1.0
        # Use same color for each metric, different line style for BN vs NoBN
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 3 distinct colors for the 3 rho metrics
        rho_colors = {
            "ρ₁ (linear)": "#E74C3C",      # Red
            "ρ₂ (pairwise)": "#3498DB",    # Blue  
            "ρ_higher (3rd+)": "#2ECC71",  # Green
        }
        rho_keys = ["ho_rho_1", "ho_rho_2", "ho_rho_higher"]
        rho_labels = ["ρ₁ (linear)", "ρ₂ (pairwise)", "ρ_higher (3rd+)"]
        
        for key, label in zip(rho_keys, rho_labels):
            color = rho_colors[label]
            
            # BN: solid line
            valid_xs, valid_ys = filter_valid(xs_bn, [m.get(key, float("nan")) for m in bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '-', color=color, linewidth=2, alpha=0.9,
                        label=f"BN: {label}", marker='o' if len(valid_xs) < 50 else None, markersize=3)
            
            # NoBN: dashed line
            valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get(key, float("nan")) for m in no_bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '--', color=color, linewidth=2, alpha=0.9,
                        label=f"NoBN: {label}", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        
        ax.set_title("Higher-Order Decomposition Magnitudes: BN vs No-BN", fontsize=12, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=10)
        ax.set_ylabel("||·||_F / ||ΔK^G||_F", fontsize=10)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / "ho_decomposition_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ ho_decomposition_comparison.png")
    
    if "ho_mean_alignment" in bn_metrics[0]:
        # Alignment statistics
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"mean_alignment": [m.get("ho_mean_alignment", float("nan")) for m in bn_metrics],
             "frac_negative": [m.get("ho_frac_neg_alignment", float("nan")) for m in bn_metrics]},
            {"mean_alignment": [m.get("ho_mean_alignment", float("nan")) for m in no_bn_metrics],
             "frac_negative": [m.get("ho_frac_neg_alignment", float("nan")) for m in no_bn_metrics]},
            "Layer Alignment Statistics: BN vs No-BN", "epoch", "value",
            out_dir / "ho_alignment_comparison.png"
        )
        print("✓ ho_alignment_comparison.png")
    
    if "ho_kta_linear" in bn_metrics[0]:
        # Label relevance KTA for each decomposition component
        plot_comparison_multi_metric(
            xs_bn, xs_no_bn,
            {"KTA(linear)": [m.get("ho_kta_linear", float("nan")) for m in bn_metrics],
             "KTA(pairwise)": [m.get("ho_kta_pairwise", float("nan")) for m in bn_metrics],
             "KTA(higher)": [m.get("ho_kta_higher_order", float("nan")) for m in bn_metrics]},
            {"KTA(linear)": [m.get("ho_kta_linear", float("nan")) for m in no_bn_metrics],
             "KTA(pairwise)": [m.get("ho_kta_pairwise", float("nan")) for m in no_bn_metrics],
             "KTA(higher)": [m.get("ho_kta_higher_order", float("nan")) for m in no_bn_metrics]},
            "Label Relevance by Decomposition Component: BN vs No-BN", "epoch", "KTA",
            out_dir / "ho_label_relevance_comparison.png"
        )
        print("✓ ho_label_relevance_comparison.png")
    
    # ===== NEW: INTERACTION DOMINANCE METRICS =====
    if "ho_interaction_dominance" in bn_metrics[0]:
        # D_max = max(M_lm) / sum(M_lm) - how dominated by single pair
        # N_eff = exp(H(p_lm)) - effective number of interacting pairs
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Style without marker keys
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: D_max (interaction dominance)
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("ho_interaction_dominance", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker, 
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("ho_interaction_dominance", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Interaction Dominance Index (D_max)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("D_max = max(M_lm) / Σ M_lm")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: N_eff (effective number of pairs)
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("ho_effective_num_pairs", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("ho_effective_num_pairs", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Effective Number of Pairs (N_eff)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("N_eff = exp(H(p_lm))")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Interaction Dominance: BN vs No-BN\n(NoBN expected to have low N_eff / high D_max)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "ho_interaction_dominance_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ ho_interaction_dominance_comparison.png")
    
    # ===== NEW: LAYER CONTRIBUTION ENTROPY =====
    if "ho_layer_contrib_entropy" in bn_metrics[0]:
        # H(p_l) and max(p_l) - depth participation metrics
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: Entropy (uniform participation = high entropy)
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("ho_layer_contrib_entropy", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("ho_layer_contrib_entropy", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Layer Contribution Entropy H(p_l)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("H(p_l) = -Σ p_l log p_l")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Max contribution
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("ho_layer_contrib_max", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("ho_layer_contrib_max", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Max Layer Contribution max(p_l)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("max(p_l)")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Layer Contribution Entropy: BN vs No-BN\n(Higher entropy = more uniform depth participation)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "ho_layer_contribution_entropy_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ ho_layer_contribution_entropy_comparison.png")
    
    # ===== NEW: TOP PAIR KTA (Label alignment of dominant interactions) =====
    if "ho_kta_top_pair_0" in bn_metrics[0]:
        # KTA for top 5 interacting pairs - shows if dominant interactions are label-aligned
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors_bn = ['#1565C0', '#1976D2', '#2196F3', '#42A5F5', '#64B5F6']  # Blue scale
        colors_no_bn = ['#BF360C', '#D84315', '#E64A19', '#FF5722', '#FF7043']  # Orange scale
        
        for i in range(5):
            kta_key = f"ho_kta_top_pair_{i}"
            
            # BN
            valid_xs, valid_ys = filter_valid(xs_bn, [m.get(kta_key, float("nan")) for m in bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '-', color=colors_bn[i], linewidth=1.5, alpha=0.8,
                        label=f"BN: Pair {i+1}", marker='o' if len(valid_xs) < 30 else None, markersize=3)
            
            # NoBN
            valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get(kta_key, float("nan")) for m in no_bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '--', color=colors_no_bn[i], linewidth=1.5, alpha=0.8,
                        label=f"NoBN: Pair {i+1}", marker='s' if len(valid_xs) < 30 else None, markersize=3)
        
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel("epoch", fontsize=11)
        ax.set_ylabel("KTA(Q_lm) for Top Pairs", fontsize=11)
        ax.set_title("Label Alignment of Top Interacting Pairs: BN vs No-BN\n(positive = label-relevant, negative = internal feedback loop)", 
                     fontsize=12, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / "ho_top_pair_kta_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ ho_top_pair_kta_comparison.png")
    
    # ===== NEW: TOP INTERACTIONS OVER TIME =====
    if "ho_top_interaction_0_value" in bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
        
        # Track top interaction pairs and their values over time for both experiments
        n_top = 5  # Number of top interactions to track
        
        for ax, (metrics_list, xs, title_prefix, cmap_name) in zip(
            axes,
            [(bn_metrics, xs_bn, "BatchNorm", "Blues"),
             (no_bn_metrics, xs_no_bn, "No-BatchNorm", "Oranges")]
        ):
            # Collect all unique layer pairs that appear in top-k at any point
            all_pairs = set()
            for row in metrics_list:
                for i in range(n_top):
                    layers_key = f"ho_top_interaction_{i}_layers"
                    if layers_key in row and not math.isnan(row[layers_key]):
                        encoded = int(row[layers_key])
                        l_idx, m_idx = encoded // 100, encoded % 100
                        all_pairs.add((min(l_idx, m_idx), max(l_idx, m_idx)))
            
            # Create color map for layer pairs
            pairs_list = sorted(all_pairs)
            n_pairs = len(pairs_list)
            cmap = plt.cm.get_cmap(cmap_name)
            colors = {pair: cmap(0.3 + 0.7 * i / max(1, n_pairs - 1)) for i, pair in enumerate(pairs_list)}
            
            # Build time series for each pair
            pair_series: Dict[Tuple[int, int], List[Optional[float]]] = {pair: [] for pair in pairs_list}
            
            for row in metrics_list:
                top_dict = {}
                for i in range(10):  # Check top 10
                    layers_key = f"ho_top_interaction_{i}_layers"
                    value_key = f"ho_top_interaction_{i}_value"
                    if layers_key in row and value_key in row:
                        if not math.isnan(row[layers_key]) and not math.isnan(row[value_key]):
                            encoded = int(row[layers_key])
                            l_idx, m_idx = encoded // 100, encoded % 100
                            pair = (min(l_idx, m_idx), max(l_idx, m_idx))
                            top_dict[pair] = row[value_key]
                
                for pair in pairs_list:
                    pair_series[pair].append(top_dict.get(pair, None))
            
            # Plot each pair
            for pair, values in pair_series.items():
                valid_epochs = []
                valid_values = []
                for e, v in zip(xs, values):
                    if v is not None:
                        valid_epochs.append(e)
                        valid_values.append(v)
                
                if valid_values:
                    label = f'L{pair[0]}-L{pair[1]}'
                    ax.plot(valid_epochs, valid_values, 'o-', color=colors[pair],
                            label=label, markersize=3, linewidth=1.5, alpha=0.8)
            
            ax.set_xlabel('Epoch', fontsize=11)
            ax.set_ylabel('Interaction Strength ||C_lm ⊙ ΔK_l ⊙ ΔK_m||_F', fontsize=11)
            ax.set_title(f'{title_prefix}', fontsize=12, fontweight='bold')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc='best', ncol=2)
        
        fig.suptitle('Top Layer-Pair Interactions Over Time: BN vs No-BN', fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "ho_top_interactions_over_time_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ ho_top_interactions_over_time_comparison.png")
    
    # =========================================================================
    # GROKKING METRICS
    # =========================================================================
    
    # ===== TOPOLOGICAL INFORMATION RATIO (τ) =====
    if "tau" in bn_metrics[0] or "tau" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: τ over time
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("tau", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("tau", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.7, label='τ=1 (full grokking)')
        ax.set_title("τ = KTA(K_gate, Y) / KTA(K_path, Y)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("τ")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Component KTAs
        ax = axes[1]
        # BN
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("tau_kta_gate", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN: KTA(K_gate)", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("tau_kta_path", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#64B5F6', linewidth=2, alpha=0.9,
                    label="BN: KTA(K_path)", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        # NoBN
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("tau_kta_gate", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN: KTA(K_gate)", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("tau_kta_path", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#FF8A65', linewidth=2, alpha=0.9,
                    label="NoBN: KTA(K_path)", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_title("Gate vs Path Kernel Label Alignment", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("KTA")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Topological Information Ratio: BN vs No-BN\n(τ→1 = circuit captures task)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_tau_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_tau_comparison.png")
    
    # ===== SHAPLEY GATE SHARE =====
    if "shap_gate_share" in bn_metrics[0] or "shap_gate_share" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: Gate share (loss-based)
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_gate_share", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN (loss)", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_gate_share", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN (loss)", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal contribution')
        ax.set_title("Gate Share (Loss-based)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("s_G = φ_G / (φ_G + φ_W)")
        ax.set_ylim(-0.1, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Gate share (accuracy-based)
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_gate_share_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN (acc)", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_gate_share_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN (acc)", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal contribution')
        ax.set_title("Gate Share (Accuracy-based)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("s_G = φ_G / (φ_G + φ_W)")
        ax.set_ylim(-0.1, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Shapley Gate Share: BN vs No-BN\n(rising s_G = info migrates to gates)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_shapley_gate_share_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_shapley_gate_share_comparison.png")
    
    # ===== SHAPLEY PHI VALUES =====
    if "shap_phi_W" in bn_metrics[0] or "shap_phi_W" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: φ_W (weight contribution)
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_phi_W", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN: φ_W", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_phi_G", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#E91E63', linewidth=2, alpha=0.9,
                    label="BN: φ_G", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_phi_W", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#1976D2', linewidth=2, alpha=0.9,
                    label="NoBN: φ_W", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_phi_G", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E91E63', linewidth=2, alpha=0.9,
                    label="NoBN: φ_G", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_title("Shapley Values (Loss Reduction)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("φ (loss reduction)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: Total improvement
        ax = axes[1]
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_total_improvement", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_total_improvement", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0, color='red', linestyle=':', alpha=0.5, label='No improvement')
        ax.set_title("Total Improvement (L_00 - L_tt)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Loss reduction")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Shapley φ Values: BN vs No-BN", fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_shapley_phi_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_shapley_phi_comparison.png")
    
    # ===== SHAPLEY HYBRID LOSSES =====
    if "shap_L_00" in bn_metrics[0] or "shap_L_00" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        loss_colors = {
            "L_00": "#9E9E9E",  # Gray - init
            "L_t0": "#2196F3",  # Blue - trained weights only
            "L_0t": "#E91E63",  # Pink - trained gates only
            "L_tt": "#4CAF50",  # Green - full trained
        }
        loss_keys = ["shap_L_00", "shap_L_t0", "shap_L_0t", "shap_L_tt"]
        loss_labels = ["L(W₀,G₀)", "L(W_t,G₀)", "L(W₀,G_t)", "L(W_t,G_t)"]
        
        # Left: BN
        ax = axes[0]
        for key, label in zip(loss_keys, loss_labels):
            color = loss_colors[key.replace("shap_", "")]
            valid_xs, valid_ys = filter_valid(xs_bn, [m.get(key, float("nan")) for m in bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '-', color=color, linewidth=2, alpha=0.9,
                        label=label, marker='o' if len(valid_xs) < 30 else None, markersize=3)
        ax.set_title("BatchNorm", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Loss")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: NoBN
        ax = axes[1]
        for key, label in zip(loss_keys, loss_labels):
            color = loss_colors[key.replace("shap_", "")]
            valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get(key, float("nan")) for m in no_bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '--', color=color, linewidth=2, alpha=0.9,
                        label=label, marker='s' if len(valid_xs) < 30 else None, markersize=3)
        ax.set_title("No-BatchNorm", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Loss")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Hybrid Configuration Losses (Swap Ablation): BN vs No-BN", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_shapley_losses_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_shapley_losses_comparison.png")
    
    # ===== SHAPLEY HYBRID ACCURACIES =====
    if "shap_acc_00" in bn_metrics[0] or "shap_acc_00" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        acc_colors = {
            "acc_00": "#9E9E9E",
            "acc_t0": "#2196F3",
            "acc_0t": "#E91E63",
            "acc_tt": "#4CAF50",
        }
        acc_keys = ["shap_acc_00", "shap_acc_t0", "shap_acc_0t", "shap_acc_tt"]
        acc_labels = ["acc(W₀,G₀)", "acc(W_t,G₀)", "acc(W₀,G_t)", "acc(W_t,G_t)"]
        
        # Left: BN
        ax = axes[0]
        for key, label in zip(acc_keys, acc_labels):
            color = acc_colors[key.replace("shap_", "")]
            valid_xs, valid_ys = filter_valid(xs_bn, [m.get(key, float("nan")) for m in bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '-', color=color, linewidth=2, alpha=0.9,
                        label=label, marker='o' if len(valid_xs) < 30 else None, markersize=3)
        ax.set_title("BatchNorm", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: NoBN
        ax = axes[1]
        for key, label in zip(acc_keys, acc_labels):
            color = acc_colors[key.replace("shap_", "")]
            valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get(key, float("nan")) for m in no_bn_metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, '--', color=color, linewidth=2, alpha=0.9,
                        label=label, marker='s' if len(valid_xs) < 30 else None, markersize=3)
        ax.set_title("No-BatchNorm", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Hybrid Configuration Accuracies (Swap Ablation): BN vs No-BN", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_shapley_accuracies_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_shapley_accuracies_comparison.png")
    
    # ===== JACOBIAN / GATE PATTERN KERNEL DECOMPOSITION =====
    if "jac_kta_W" in bn_metrics[0] or "jac_kta_W" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: KTA comparison
        ax = axes[0]
        # BN
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("jac_kta_W", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN: KTA(K_W)", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("jac_kta_G", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#E91E63', linewidth=2, alpha=0.9,
                    label="BN: KTA(K_G)", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        # NoBN
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("jac_kta_W", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#1976D2', linewidth=2, alpha=0.9,
                    label="NoBN: KTA(K_W)", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("jac_kta_G", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E91E63', linewidth=2, alpha=0.9,
                    label="NoBN: KTA(K_G)", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_title("Weight NTK vs Gate Pattern Kernel", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("KTA")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: Gate share in kernel space
        ax = axes[1]
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("jac_gate_share_kernel", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("jac_gate_share_kernel", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal share')
        ax.set_title("Gate Share in Kernel Space", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("s_G^K = |KTA_G| / (|KTA_G| + |KTA_W|)")
        ax.set_ylim(-0.1, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Kernel Decomposition: BN vs No-BN", fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_jacobian_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_jacobian_comparison.png")
    
    # ===== GROKKING SUMMARY PLOT (3 key metrics) =====
    has_tau = "tau" in bn_metrics[0] or "tau" in no_bn_metrics[0]
    has_gate_share = "shap_gate_share" in bn_metrics[0] or "shap_gate_share" in no_bn_metrics[0]
    if has_tau and has_gate_share:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: τ
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("tau", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("tau", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.7)
        ax.set_title("τ (Topological Info Ratio)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("τ = KTA_gate / KTA_path")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Middle: Shapley gate share
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_gate_share", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_gate_share", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("s_G (Shapley Gate Share)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("s_G = φ_G / (φ_G + φ_W)")
        ax.set_ylim(-0.1, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Test accuracy
        ax = axes[2]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("test_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("test_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Test Accuracy", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Grokking Summary: BN vs No-BN\n(τ→1 & s_G↑ = info migrates to circuit structure)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_summary_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_summary_comparison.png")
    
    # ===== SWAP SENSITIVITY INDEX =====
    if "swap_E_G" in bn_metrics[0] or "swap_E_G" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: E_G and E_W
        ax = axes[0]
        # BN
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("swap_E_G", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN: E_G", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("swap_E_W", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#64B5F6', linewidth=2, alpha=0.9,
                    label="BN: E_W", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        # NoBN
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("swap_E_G", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN: E_G", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("swap_E_W", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#FF8A65', linewidth=2, alpha=0.9,
                    label="NoBN: E_W", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_title("Swap Sensitivity (E_G, E_W)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Essentiality")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: Relative E_G
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("swap_relative_E_G", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("swap_relative_E_G", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("Relative Gate Essentiality", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("rel_E_G = |E_G|/(|E_G|+|E_W|)")
        ax.set_ylim(-0.1, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Swap Sensitivity Index: BN vs No-BN\n(E_G = how essential are trained gates)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_swap_sensitivity_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_swap_sensitivity_comparison.png")
    
    # ===== GATE READOUT SCORE =====
    if "gate_readout_acc" in bn_metrics[0] or "gate_readout_acc" in no_bn_metrics[0]:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # BN
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_readout_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN: gate probe", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("test_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#64B5F6', linewidth=1.5, alpha=0.7,
                    label="BN: model test", marker='.' if len(valid_xs) < 50 else None, markersize=2)
        # NoBN
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_readout_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN: gate probe", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("test_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#FF8A65', linewidth=1.5, alpha=0.7,
                    label="NoBN: model test", marker='.' if len(valid_xs) < 50 else None, markersize=2)
        
        ax.set_title("Gate Readout Score: BN vs No-BN\n(high = labels decodable from gates)", 
                     fontsize=12, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / "grok_gate_readout_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_gate_readout_comparison.png")
    
    # ===== GATE HAMMING DISTANCES (COMPREHENSIVE) =====
    has_hamming_metrics = (
        ("gate_hamming_gap" in bn_metrics[0] or "gate_hamming_gap" in no_bn_metrics[0]) and
        ("gate_within_class_hamming" in bn_metrics[0] or "gate_within_class_hamming" in no_bn_metrics[0]) and
        ("gate_between_class_hamming" in bn_metrics[0] or "gate_between_class_hamming" in no_bn_metrics[0])
    )
    
    if has_hamming_metrics:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Top-left: Within-class hamming distance
        ax = axes[0, 0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_within_class_hamming", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_within_class_hamming", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Within-Class Hamming Distance", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Mean Hamming distance\n(same class)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Top-right: Between-class hamming distance
        ax = axes[0, 1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_between_class_hamming", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_between_class_hamming", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Between-Class Hamming Distance", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Mean Hamming distance\n(different classes)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Bottom-left: Hamming gap
        ax = axes[1, 0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_hamming_gap", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_hamming_gap", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("Hamming Gap (between - within)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Gap")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Bottom-right: Gate NN accuracy
        ax = axes[1, 1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_nn_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_nn_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Gate NN Accuracy", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Gate Hamming Distance Metrics: BN vs No-BN\n(positive gap & high NN acc = classes have distinct gate patterns)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "gate_hamming_distances_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ gate_hamming_distances_comparison.png")
    
    # ===== GATE BETWEEN-CLASS HAMMING DISTANCE (STANDALONE) =====
    if "gate_between_class_hamming" in bn_metrics[0] or "gate_between_class_hamming" in no_bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"gate_between_class_hamming": [m.get("gate_between_class_hamming", float("nan")) for m in bn_metrics]},
            {"gate_between_class_hamming": [m.get("gate_between_class_hamming", float("nan")) for m in no_bn_metrics]},
            "Gate Between-Class Hamming Distance: BN vs No-BN", "epoch", "Hamming distance",
            out_dir / "gate_between_class_hamming_comparison.png"
        )
        print("✓ gate_between_class_hamming_comparison.png")
    
    # ===== GATE WITHIN-CLASS HAMMING DISTANCE (STANDALONE) =====
    if "gate_within_class_hamming" in bn_metrics[0] or "gate_within_class_hamming" in no_bn_metrics[0]:
        plot_comparison(
            xs_bn, xs_no_bn,
            {"gate_within_class_hamming": [m.get("gate_within_class_hamming", float("nan")) for m in bn_metrics]},
            {"gate_within_class_hamming": [m.get("gate_within_class_hamming", float("nan")) for m in no_bn_metrics]},
            "Gate Within-Class Hamming Distance: BN vs No-BN", "epoch", "Hamming distance",
            out_dir / "gate_within_class_hamming_comparison.png"
        )
        print("✓ gate_within_class_hamming_comparison.png")
    
    # ===== GATE SEPARATION (GAP + NN ACC) =====
    if "gate_hamming_gap" in bn_metrics[0] or "gate_hamming_gap" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        bn_style_no_marker = {k: v for k, v in BN_STYLE.items() if k not in ('marker', 'markersize')}
        no_bn_style_no_marker = {k: v for k, v in NO_BN_STYLE.items() if k not in ('marker', 'markersize')}
        
        # Left: Hamming gap
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_hamming_gap", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_hamming_gap", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("Gate Hamming Gap", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("between - within class")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Right: Gate NN accuracy
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_nn_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="BN", **bn_style_no_marker,
                    marker='o' if len(valid_xs) < 50 else None, markersize=4)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_nn_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, label="NoBN", **no_bn_style_no_marker,
                    marker='s' if len(valid_xs) < 50 else None, markersize=4)
        ax.set_title("Gate NN Accuracy", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Gate Separation: BN vs No-BN\n(high = classes have distinct gate patterns)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_gate_separation_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_gate_separation_comparison.png")
    
    # ===== SHAPLEY INTERACTION (non-additivity) =====
    if "shap_interaction" in bn_metrics[0] or "shap_interaction" in no_bn_metrics[0]:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # BN
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_interaction", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN: interaction", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        # NoBN
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_interaction", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN: interaction", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='Additive (I=0)')
        ax.set_title("Shapley Interaction: BN vs No-BN\n(|I| large = weights & gates strongly coupled)", 
                     fontsize=12, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=10)
        ax.set_ylabel("I = L₀₀ - L_t₀ - L₀_t + L_tt", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / "grok_shapley_interaction_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_shapley_interaction_comparison.png")
    
    # ===== SHAPLEY SYNERGY (super-additivity) =====
    if "shap_synergy" in bn_metrics[0] or "shap_synergy" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: Loss-based synergy
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_synergy", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_synergy", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        # Shade super-additive region
        ylim = ax.get_ylim()
        if ylim[1] > 0:
            ax.axhspan(0, ylim[1], alpha=0.1, color='green')
        if ylim[0] < 0:
            ax.axhspan(ylim[0], 0, alpha=0.1, color='red')
        ax.set_title("Synergy (Loss-based)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("synergy = V({W,G}) - V({W}) - V({G})")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: Accuracy-based synergy
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_synergy_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_synergy_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ylim = ax.get_ylim()
        if ylim[1] > 0:
            ax.axhspan(0, ylim[1], alpha=0.1, color='green')
        if ylim[0] < 0:
            ax.axhspan(ylim[0], 0, alpha=0.1, color='red')
        ax.set_title("Synergy (Accuracy-based)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("synergy")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Shapley Synergy: BN vs No-BN\n(positive = weights only help with right gates)", 
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_shapley_synergy_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_shapley_synergy_comparison.png")
    
    # ===== RAW VS ABSOLUTE GATE SHARE =====
    if "shap_gate_share_abs" in bn_metrics[0] or "shap_gate_share_abs" in no_bn_metrics[0]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: Raw gate share (can be outside [0,1] - indicates pathology)
        ax = axes[0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_gate_share", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_gate_share", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0, color='red', linestyle=':', alpha=0.5, label='φ_G = 0')
        ax.axhline(y=1, color='green', linestyle=':', alpha=0.5, label='φ_W = 0')
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("Raw Gate Share s_G = φ_G/(φ_G+φ_W)\n(outside [0,1] = non-additive)", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("s_G (raw, can be unbounded)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Right: Absolute gate share (always in [0,1])
        ax = axes[1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_gate_share_abs", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_gate_share_abs", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal')
        ax.set_title("Absolute Gate Share |φ_G|/(|φ_G|+|φ_W|)\n(always in [0,1])", fontsize=11, fontweight='bold')
        ax.set_xlabel("epoch")
        ax.set_ylabel("s_G (absolute)")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Gate Share Comparison: Raw vs Absolute", fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_gate_share_raw_vs_abs_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_gate_share_raw_vs_abs_comparison.png")
    
    # ===== TAU PROBE RATIO (readout_acc / model_test_acc) =====
    if "gate_readout_acc" in bn_metrics[0] or "gate_readout_acc" in no_bn_metrics[0]:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Compute tau_probe = readout_acc / model_test_acc
        def compute_tau_probe(metrics):
            tau_probes = []
            for m in metrics:
                readout = m.get("gate_readout_acc", float("nan"))
                model = m.get("test_acc", float("nan"))
                if not np.isnan(readout) and not np.isnan(model) and model > 0.01:
                    tau_probes.append(readout / model)
                else:
                    tau_probes.append(float("nan"))
            return tau_probes
        
        # BN
        tau_probe_bn = compute_tau_probe(bn_metrics)
        valid_xs, valid_ys = filter_valid(xs_bn, tau_probe_bn)
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', color='#1976D2', linewidth=2, alpha=0.9,
                    label="BN", marker='o' if len(valid_xs) < 50 else None, markersize=3)
        # NoBN
        tau_probe_no_bn = compute_tau_probe(no_bn_metrics)
        valid_xs, valid_ys = filter_valid(xs_no_bn, tau_probe_no_bn)
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', color='#E64A19', linewidth=2, alpha=0.9,
                    label="NoBN", marker='s' if len(valid_xs) < 50 else None, markersize=3)
        
        ax.axhline(y=1, color='green', linestyle='--', alpha=0.5, label='τ_probe = 1 (gates = model)')
        ax.set_title("τ_probe = Gate Readout / Model Accuracy\n(→1 means info fully encoded in gates)", 
                     fontsize=12, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=10)
        ax.set_ylabel("τ_probe", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / "grok_tau_probe_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_tau_probe_comparison.png")
    
    # ===== REYNOLDS NUMBER (Topological) =====
    if "ode_coherence" in bn_metrics[0] and "ode_remainder" in bn_metrics[0] and "ode_mobility_mean" in bn_metrics[0]:
        def compute_reynolds(metrics):
            reynolds = []
            for m in metrics:
                coherence = m.get("ode_coherence", float("nan"))
                remainder = m.get("ode_remainder", float("nan"))
                mobility = m.get("ode_mobility_mean", float("nan"))
                if not (math.isnan(coherence) or math.isnan(remainder) or math.isnan(mobility)):
                    eps = 1e-12
                    re = (coherence / (abs(remainder) + eps)) * mobility
                    reynolds.append(re)
                else:
                    reynolds.append(float("nan"))
            return reynolds
        
        reynolds_bn = compute_reynolds(bn_metrics)
        reynolds_no_bn = compute_reynolds(no_bn_metrics)
        
        plot_comparison(
            xs_bn, xs_no_bn,
            {"Re_topo": reynolds_bn},
            {"Re_topo": reynolds_no_bn},
            r"Topological Reynolds Number: $Re_{topo} = \frac{\gamma}{\rho} \times \mu$ (BN vs No-BN)", 
            "epoch", r"$Re_{topo}$",
            out_dir / "reynolds_number_comparison.png",
            log_y=True
        )
        print("✓ reynolds_number_comparison.png")
    
    # ===== CIRCUIT LAMBDA =====
    if "ho_rho_1" in bn_metrics[0] and "ho_rho_2" in bn_metrics[0] and "ho_rho_higher" in bn_metrics[0] and "ode_mobility_mean" in bn_metrics[0]:
        def compute_circuit_lambda(metrics):
            lambdas = []
            for m in metrics:
                rho_1 = m.get("ho_rho_1", float("nan"))
                rho_2 = m.get("ho_rho_2", float("nan"))
                rho_higher = m.get("ho_rho_higher", float("nan"))
                mobility = m.get("ode_mobility_mean", float("nan"))
                if not (math.isnan(rho_1) or math.isnan(rho_2) or math.isnan(rho_higher) or math.isnan(mobility)):
                    eps = 1e-12
                    signal = rho_1 + rho_2
                    noise = rho_higher + eps
                    lambda_val = (signal / noise) * math.tanh(mobility)
                    lambdas.append(lambda_val)
                else:
                    lambdas.append(float("nan"))
            return lambdas
        
        lambda_bn = compute_circuit_lambda(bn_metrics)
        lambda_no_bn = compute_circuit_lambda(no_bn_metrics)
        
        plot_comparison(
            xs_bn, xs_no_bn,
            {"Lambda": lambda_bn},
            {"Lambda": lambda_no_bn},
            r"Circuit Lambda: $\Lambda = \frac{\rho_1 + \rho_2}{\rho_{higher} + \epsilon} \times \tanh(\mu)$ (BN vs No-BN)", 
            "epoch", r"$\Lambda$",
            out_dir / "circuit_lambda_comparison.png",
            log_y=True
        )
        print("✓ circuit_lambda_comparison.png")
    
    # ===== COMPREHENSIVE GROKKING DASHBOARD =====
    has_tau = "tau" in bn_metrics[0] or "tau" in no_bn_metrics[0]
    has_readout = "gate_readout_acc" in bn_metrics[0] or "gate_readout_acc" in no_bn_metrics[0]
    has_e_g = "swap_E_G" in bn_metrics[0] or "swap_E_G" in no_bn_metrics[0]
    has_hamming = "gate_hamming_gap" in bn_metrics[0] or "gate_hamming_gap" in no_bn_metrics[0]
    
    if has_tau and has_readout and has_e_g and has_hamming:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        bn_style = {'color': '#1976D2', 'linewidth': 2, 'alpha': 0.9}
        no_bn_style = {'color': '#E64A19', 'linewidth': 2, 'alpha': 0.9, 'linestyle': '--'}
        
        # Row 1: Basic accuracy + Tau + Gate Readout
        # (0,0): Train/Test accuracy
        ax = axes[0, 0]
        for metrics, xs, style, label_prefix in [
            (bn_metrics, xs_bn, '-', 'BN'),
            (no_bn_metrics, xs_no_bn, '--', 'NoBN')
        ]:
            color = '#1976D2' if label_prefix == 'BN' else '#E64A19'
            valid_xs, valid_ys = filter_valid(xs, [m.get("train_acc", float("nan")) for m in metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, style, color=color, linewidth=1.5, alpha=0.5,
                        label=f"{label_prefix}: train")
            valid_xs, valid_ys = filter_valid(xs, [m.get("test_acc", float("nan")) for m in metrics])
            if valid_xs:
                ax.plot(valid_xs, valid_ys, style, color=color, linewidth=2, alpha=0.9,
                        label=f"{label_prefix}: test")
        ax.set_title("Accuracy", fontsize=10, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylabel("Accuracy", fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        
        # (0,1): Tau
        ax = axes[0, 1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("tau", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', **bn_style, label="BN",
                    marker='o' if len(valid_xs) < 30 else None, markersize=2)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("tau", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', **no_bn_style, label="NoBN",
                    marker='s' if len(valid_xs) < 30 else None, markersize=2)
        ax.axhline(y=1, color='green', linestyle=':', alpha=0.5)
        ax.set_title("τ = KTA(K_gate)/KTA(K_path)", fontsize=10, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylabel("τ", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        
        # (0,2): Gate Readout Score
        ax = axes[0, 2]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_readout_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', **bn_style, label="BN",
                    marker='o' if len(valid_xs) < 30 else None, markersize=2)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_readout_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', **no_bn_style, label="NoBN",
                    marker='s' if len(valid_xs) < 30 else None, markersize=2)
        ax.axhline(y=1, color='green', linestyle=':', alpha=0.5)
        ax.set_title("Gate Readout Accuracy\n(labels from gates)", fontsize=10, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylabel("Probe Acc", fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        
        # Row 2: E_G + Hamming Gap + Gate Share
        # (1,0): E_G (Gate Essentiality)
        ax = axes[1, 0]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("swap_E_G", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', **bn_style, label="BN",
                    marker='o' if len(valid_xs) < 30 else None, markersize=2)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("swap_E_G", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', **no_bn_style, label="NoBN",
                    marker='s' if len(valid_xs) < 30 else None, markersize=2)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_title("E_G = Gate Essentiality\n(Acc_tt - Acc_t0)", fontsize=10, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylabel("E_G", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        
        # (1,1): Hamming Gap
        ax = axes[1, 1]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("gate_hamming_gap", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', **bn_style, label="BN",
                    marker='o' if len(valid_xs) < 30 else None, markersize=2)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("gate_hamming_gap", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', **no_bn_style, label="NoBN",
                    marker='s' if len(valid_xs) < 30 else None, markersize=2)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_title("Gate Hamming Gap\n(class separation)", fontsize=10, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylabel("Gap", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        
        # (1,2): Shapley Gate Share (Accuracy-based)
        ax = axes[1, 2]
        valid_xs, valid_ys = filter_valid(xs_bn, [m.get("shap_gate_share_acc", float("nan")) for m in bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '-', **bn_style, label="BN",
                    marker='o' if len(valid_xs) < 30 else None, markersize=2)
        valid_xs, valid_ys = filter_valid(xs_no_bn, [m.get("shap_gate_share_acc", float("nan")) for m in no_bn_metrics])
        if valid_xs:
            ax.plot(valid_xs, valid_ys, '--', **no_bn_style, label="NoBN",
                    marker='s' if len(valid_xs) < 30 else None, markersize=2)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("Gate Share (Shapley, Acc)\ns_G = φ_G/(φ_G+φ_W)", fontsize=10, fontweight='bold')
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylabel("s_G", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        
        fig.suptitle("Grokking Dashboard: BN vs No-BN\n(↑ in all metrics = info migrates to gates)", 
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(out_dir / "grok_dashboard_comparison.png", dpi=180, bbox_inches='tight')
        plt.close()
        print("✓ grok_dashboard_comparison.png")
    
    print(f"\n✅ All comparison plots saved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare BatchNorm vs No-BatchNorm experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python scripts/compare_bn_experiments.py \\
        --bn_path runs/cifar10_resnet18/20251221_232641_seed0_bn1_wd0.0005 \\
        --no_bn_path runs/cifar10_resnet18/20251221_xxxxxx_seed0_bn0_wd0.0005 \\
        --out_dir comparisons/bn_vs_nobn
        """
    )
    parser.add_argument("--bn_path", type=Path, required=True,
                        help="Path to experiment with BatchNorm")
    parser.add_argument("--no_bn_path", type=Path, required=True,
                        help="Path to experiment without BatchNorm")
    parser.add_argument("--out_dir", type=Path, required=True,
                        help="Output directory for comparison plots")
    
    args = parser.parse_args()
    
    # Validate paths
    if not (args.bn_path / "metrics.csv").exists():
        print(f"Error: metrics.csv not found in {args.bn_path}")
        return
    if not (args.no_bn_path / "metrics.csv").exists():
        print(f"Error: metrics.csv not found in {args.no_bn_path}")
        return
    
    compare_experiments(args.bn_path, args.no_bn_path, args.out_dir)


if __name__ == "__main__":
    main()

