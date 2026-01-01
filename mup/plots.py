"""
Plotting utilities for μP experiments.

Creates comparison plots across widths and parameterization modes.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# Color schemes for parameterization modes
MODE_COLORS = {
    "std": "#E63946",  # Red
    "mup": "#457B9D",  # Blue
}

# Width colors (darker = wider)
def get_width_color(width: int, mode: str) -> str:
    """Get color for a specific width within a mode."""
    base_color = MODE_COLORS.get(mode, "#666666")
    # Vary lightness based on width (log scale)
    widths = [128, 256, 512, 1024, 2048]
    if width in widths:
        idx = widths.index(width)
        lightness = 0.3 + 0.5 * (1 - idx / (len(widths) - 1))  # 0.3 to 0.8
    else:
        lightness = 0.5
    
    # Convert to RGB, adjust lightness, convert back
    rgb = mcolors.to_rgb(base_color)
    # Simple lightness adjustment
    rgb_adj = tuple(min(1.0, c * lightness + (1 - lightness) * 0.9) for c in rgb)
    return mcolors.to_hex(rgb_adj)


def load_run_metrics(run_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load metrics and config from a run directory."""
    metrics_file = run_dir / "metrics.csv"
    config_file = run_dir / "config.resolved.json"
    
    if not metrics_file.exists():
        raise FileNotFoundError(f"No metrics.csv in {run_dir}")
    
    df = pd.read_csv(metrics_file)
    
    config = {}
    if config_file.exists():
        with open(config_file) as f:
            config = json.load(f)
    
    return df, config


def collect_sweep_results(
    runs_dir: Path,
    exp_name: str = "mup_fashionmnist",
) -> pd.DataFrame:
    """
    Collect results from all runs in a sweep.
    
    Returns a DataFrame with one row per run, containing:
    - Configuration parameters
    - Final metrics
    - Early-time metrics (epoch 1, 5, 10, 20)
    """
    exp_dir = runs_dir / exp_name
    if not exp_dir.exists():
        raise FileNotFoundError(f"No experiment directory: {exp_dir}")
    
    results = []
    
    for run_dir in sorted(exp_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        
        try:
            df, config = load_run_metrics(run_dir)
        except Exception as e:
            print(f"Skipping {run_dir}: {e}")
            continue
        
        # Extract config
        model_cfg = config.get("model", {})
        training_cfg = config.get("training", {})
        
        row = {
            "run_id": run_dir.name,
            "param_mode": model_cfg.get("param_mode", "unknown"),
            "width": model_cfg.get("width", 0),
            "depth": model_cfg.get("depth", 0),
            "base_width": model_cfg.get("base_width", 256),
            "lr": training_cfg.get("lr", 0),
            "weight_decay": training_cfg.get("weight_decay", 0),
            "seed": config.get("seed", 0),
        }
        
        # Final metrics
        final = df.iloc[-1]
        for col in df.columns:
            if col != "epoch":
                row[f"final_{col}"] = final[col]
        
        # Early-time metrics (epochs 1, 5, 10, 20)
        for ep in [1, 5, 10, 20]:
            ep_df = df[df["epoch"] == ep]
            if len(ep_df) > 0:
                ep_row = ep_df.iloc[0]
                for col in df.columns:
                    if col != "epoch":
                        row[f"ep{ep}_{col}"] = ep_row[col]
        
        # Max metrics (across all epochs)
        for col in ["train_acc", "test_acc", "G_KTA_train", "G_KTA_test"]:
            if col in df.columns:
                row[f"max_{col}"] = df[col].max()
        
        results.append(row)
    
    return pd.DataFrame(results)


def plot_width_scaling(
    results: pd.DataFrame,
    metric: str,
    output_path: Path,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    log_x: bool = True,
    aggregate: str = "mean",  # "mean", "median", or "all"
) -> None:
    """
    Plot a metric vs width for each parameterization mode.
    
    Args:
        results: DataFrame from collect_sweep_results
        metric: Column name (without final_/ep*_ prefix)
        output_path: Where to save the plot
        title: Plot title
        ylabel: Y-axis label
        log_x: Use log scale for x-axis
        aggregate: How to aggregate across seeds
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    widths = sorted(results["width"].unique())
    modes = sorted(results["param_mode"].unique())
    
    for mode in modes:
        mode_df = results[results["param_mode"] == mode]
        
        if aggregate == "all":
            # Plot all seeds as transparent points
            for seed in mode_df["seed"].unique():
                seed_df = mode_df[mode_df["seed"] == seed]
                ax.scatter(seed_df["width"], seed_df[metric],
                          color=MODE_COLORS.get(mode, "#666"), alpha=0.3, s=30)
        
        # Aggregate stats
        grouped = mode_df.groupby("width")[metric]
        if aggregate == "median":
            means = grouped.median()
        else:
            means = grouped.mean()
        stds = grouped.std()
        
        # Plot line with error band
        x = np.array(means.index)
        y = np.array(means.values)
        err = np.array(stds.values)
        
        color = MODE_COLORS.get(mode, "#666")
        ax.plot(x, y, 'o-', color=color, label=mode.upper(), linewidth=2, markersize=8)
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.2)
    
    ax.set_xlabel("Width", fontsize=12)
    ax.set_ylabel(ylabel or metric, fontsize=12)
    if title:
        ax.set_title(title, fontsize=14)
    if log_x:
        ax.set_xscale("log", base=2)
        ax.set_xticks(widths)
        ax.set_xticklabels([str(w) for w in widths])
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_lr_transfer(
    results: pd.DataFrame,
    metric: str,
    output_path: Path,
    title: Optional[str] = None,
) -> None:
    """
    Plot metric vs LR for each width, comparing STD vs μP.
    
    This shows whether the optimal LR transfers across widths.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for ax, mode in zip(axes, ["std", "mup"]):
        mode_df = results[results["param_mode"] == mode]
        widths = sorted(mode_df["width"].unique())
        lrs = sorted(mode_df["lr"].unique())
        
        for width in widths:
            width_df = mode_df[mode_df["width"] == width]
            grouped = width_df.groupby("lr")[metric].mean()
            
            color = get_width_color(width, mode)
            ax.plot(grouped.index, grouped.values, 'o-',
                   label=f"W={width}", color=color, linewidth=2, markersize=6)
        
        ax.set_xscale("log")
        ax.set_xlabel("Learning Rate", fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f"{mode.upper()}", fontsize=14)
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
    
    if title:
        fig.suptitle(title, fontsize=16, y=1.02)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_early_dynamics(
    results: pd.DataFrame,
    metric: str,
    output_path: Path,
    epochs: List[int] = [1, 5, 10, 20],
    title: Optional[str] = None,
) -> None:
    """
    Plot metric evolution at early epochs across widths.
    
    Shows whether early-time dynamics are width-invariant (μP prediction).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for ax, mode in zip(axes, ["std", "mup"]):
        mode_df = results[results["param_mode"] == mode]
        widths = sorted(mode_df["width"].unique())
        
        for width in widths:
            width_df = mode_df[mode_df["width"] == width]
            
            # Collect early epoch values
            epoch_vals = []
            for ep in epochs:
                col = f"ep{ep}_{metric}"
                if col in width_df.columns:
                    val = width_df[col].mean()
                    epoch_vals.append((ep, val))
            
            if epoch_vals:
                x, y = zip(*epoch_vals)
                color = get_width_color(width, mode)
                ax.plot(x, y, 'o-', label=f"W={width}", color=color,
                       linewidth=2, markersize=6)
        
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f"{mode.upper()}", fontsize=14)
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
    
    if title:
        fig.suptitle(title, fontsize=16, y=1.02)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_metric_comparison_grid(
    results: pd.DataFrame,
    metrics: List[str],
    output_path: Path,
    prefix: str = "final_",
) -> None:
    """
    Create a grid of width-scaling plots for multiple metrics.
    """
    n_metrics = len(metrics)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = np.array(axes).reshape(-1)
    
    widths = sorted(results["width"].unique())
    modes = sorted(results["param_mode"].unique())
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        col_name = f"{prefix}{metric}"
        
        if col_name not in results.columns:
            ax.text(0.5, 0.5, f"No data for {metric}",
                   ha="center", va="center", transform=ax.transAxes)
            continue
        
        for mode in modes:
            mode_df = results[results["param_mode"] == mode]
            grouped = mode_df.groupby("width")[col_name]
            means = grouped.mean()
            stds = grouped.std()
            
            x = np.array(means.index)
            y = np.array(means.values)
            err = np.array(stds.values)
            
            color = MODE_COLORS.get(mode, "#666")
            ax.plot(x, y, 'o-', color=color, label=mode.upper(), linewidth=2)
            ax.fill_between(x, y - err, y + err, color=color, alpha=0.2)
        
        ax.set_xscale("log", base=2)
        ax.set_xticks(widths)
        ax.set_xticklabels([str(w) for w in widths], fontsize=8)
        ax.set_xlabel("Width")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="best", fontsize=8)
    
    # Hide unused axes
    for i in range(n_metrics, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_summary_plots(
    runs_dir: Path,
    exp_name: str = "mup_fashionmnist",
    output_dir: Optional[Path] = None,
) -> None:
    """
    Generate all summary plots for a μP sweep.
    """
    if output_dir is None:
        output_dir = runs_dir / exp_name / "_summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect results
    results = collect_sweep_results(runs_dir, exp_name)
    results.to_csv(output_dir / "sweep_results.csv", index=False)
    print(f"Collected {len(results)} runs")
    
    # Key metrics for width scaling
    key_metrics = [
        "test_acc", "train_acc",
        "G_KTA_train", "G_KTA_test",
        "pav_path_train", "pav_gate_train",
        "rba_path_train", "rba_gate_train",
        "gate_rank", "gate_effective_rank",
        "path_rank", "path_effective_rank",
    ]
    
    # Width scaling plots
    for metric in key_metrics:
        col_name = f"final_{metric}"
        if col_name in results.columns:
            plot_width_scaling(
                results, col_name,
                output_path=output_dir / f"width_scaling_{metric}.png",
                title=f"{metric} vs Width",
                ylabel=metric,
            )
    
    # LR transfer plots
    for metric in ["test_acc", "G_KTA_test"]:
        col_name = f"final_{metric}"
        if col_name in results.columns:
            plot_lr_transfer(
                results, col_name,
                output_path=output_dir / f"lr_transfer_{metric}.png",
                title=f"LR Transfer: {metric}",
            )
    
    # Early dynamics
    for metric in ["train_acc", "test_acc", "G_KTA_train"]:
        plot_early_dynamics(
            results, metric,
            output_path=output_dir / f"early_dynamics_{metric}.png",
            title=f"Early Dynamics: {metric}",
        )
    
    # Metric grid
    plot_metric_comparison_grid(
        results,
        metrics=["test_acc", "G_KTA_test", "gate_rank", "rba_path_train",
                 "pav_path_train", "path_effective_rank"],
        output_path=output_dir / "metric_grid.png",
    )
    
    print(f"Saved plots to: {output_dir}")


if __name__ == "__main__":
    import argparse
    
    p = argparse.ArgumentParser(description="Generate μP summary plots")
    p.add_argument("--runs-dir", type=str, default="runs",
                   help="Runs directory")
    p.add_argument("--exp-name", type=str, default="mup_fashionmnist",
                   help="Experiment name")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Output directory for plots")
    
    args = p.parse_args()
    
    generate_all_summary_plots(
        Path(args.runs_dir),
        args.exp_name,
        Path(args.output_dir) if args.output_dir else None,
    )

