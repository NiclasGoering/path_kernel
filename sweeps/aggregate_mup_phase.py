"""
Aggregate phase plot for MuP vs NTK with label encoding alpha and test error coloring.

Plots E_min vs r_PR_min_norm trajectories:
- NTK: green
- MuP: blue
- Alpha based on label_encoding strength (0.0 → 0.1, 1.0 → 1.0)
- Mean over seeds
- Final point colored by test error (viridis colormap)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_metrics_csv(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols: Dict[str, List[float]] = {k: [] for k in reader.fieldnames or []}
        for row in reader:
            for k, v in row.items():
                try:
                    cols[k].append(float(v))
                except Exception:
                    cols[k].append(float("nan"))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def last_finite(arr: np.ndarray) -> float:
    """Return the last finite value in the array, or NaN if none exist."""
    if arr.size == 0:
        return float("nan")
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return float("nan")
    finite_indices = np.where(finite_mask)[0]
    return float(arr[finite_indices[-1]])


def get_cfg(d: Dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def extract_label_encoding(cfg: Dict[str, Any], run_name: str) -> float:
    """Extract label_encoding value from config or run name."""
    # First try config
    label_encoding = get_cfg(cfg, "data.label_encoding")
    if label_encoding is None:
        label_encoding = cfg.get("data", {}).get("label_encoding", 0.0)
    
    # Convert bool to float if needed
    if isinstance(label_encoding, bool):
        label_encoding = 1.0 if label_encoding else 0.0
    else:
        label_encoding = float(label_encoding) if label_encoding is not None else 0.0
    
    # Fallback: check run name for _rich pattern
    if label_encoding == 0.0 and "_rich" in run_name:
        # Try to extract strength from run name (e.g., _rich0.30)
        match = re.search(r"_rich([\d.]+)", run_name)
        if match:
            label_encoding = float(match.group(1))
        elif "_rich" in run_name and "rich0" not in run_name:
            # Just "_rich" without number means 1.0
            label_encoding = 1.0
    
    return max(0.0, min(1.0, label_encoding))  # Clamp to [0, 1]


def label_encoding_to_alpha(label_encoding: float) -> float:
    """Convert label_encoding strength to alpha value.
    
    Args:
        label_encoding: Strength in [0.0, 1.0]
    
    Returns:
        Alpha in [0.1, 1.0]
    """
    # Linear interpolation: 0.0 → 0.1, 1.0 → 1.0
    return 0.1 + 0.9 * label_encoding


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate MuP vs NTK phase plot with label encoding")
    ap.add_argument("--runs_dir", type=str, required=True,
                    help="Directory containing run subfolders (e.g. runs/mup_fashionmnist_lazyrich_big).")
    ap.add_argument("--out_dir", type=str, required=True,
                    help="Output directory for summary plots.")
    ap.add_argument("--param_mode_key", type=str, default="model.param_mode",
                    help="Config key for param_mode (mup/ntk).")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find all run directories
    run_dirs = [p for p in runs_dir.glob("*") if p.is_dir() and
                (p / "metrics.csv").exists() and (p / "config.resolved.json").exists()]
    if not run_dirs:
        raise SystemExit(f"No runs found under: {runs_dir}")

    print(f"Found {len(run_dirs)} run directories")

    # Group runs by (param_mode, label_encoding, seed)
    # Then we'll average over seeds
    grouped_data: Dict[Tuple[str, float], List[Dict[str, Any]]] = defaultdict(list)

    for rd in run_dirs:
        cfg = load_json(rd / "config.resolved.json")
        
        param_mode = get_cfg(cfg, args.param_mode_key)
        if param_mode is None:
            param_mode = cfg.get("model", {}).get("param_mode", "std")
        
        # Only process NTK and MuP
        if param_mode not in ["ntk", "mup"]:
            continue
        
        label_encoding = extract_label_encoding(cfg, rd.name)
        seed = int(cfg.get("seed", -1))
        
        m = read_metrics_csv(rd / "metrics.csv")
        
        # Extract trajectory data
        if "ode_E_min" not in m or "ode_r_PR_min_norm" not in m:
            continue
        
        E_min = m["ode_E_min"]
        r_PR_min_norm = m["ode_r_PR_min_norm"]
        test_acc = m.get("test_acc", np.array([np.nan]))
        
        if E_min.size == 0 or r_PR_min_norm.size == 0:
            continue
        
        # Get final test accuracy
        test_acc_final = last_finite(test_acc) if test_acc.size > 0 else float("nan")
        
        # Store grouped by (param_mode, label_encoding)
        key = (param_mode, label_encoding)
        grouped_data[key].append({
            "seed": seed,
            "E_min": E_min,
            "r_PR_min_norm": r_PR_min_norm,
            "test_acc_final": test_acc_final,
            "epochs": m.get("epoch", np.arange(len(E_min))),
        })
    
    print(f"Grouped into {len(grouped_data)} (param_mode, label_encoding) combinations")
    
    # Compute mean trajectories over seeds
    averaged_trajectories = []
    for (param_mode, label_encoding), runs in grouped_data.items():
        if len(runs) == 0:
            continue
        
        # Find common epoch range (use minimum length)
        min_length = min(len(r["E_min"]) for r in runs)
        
        # Stack trajectories and compute mean
        E_min_stack = np.array([r["E_min"][:min_length] for r in runs])
        r_PR_stack = np.array([r["r_PR_min_norm"][:min_length] for r in runs])
        
        # Compute mean, handling NaNs
        E_min_mean = np.nanmean(E_min_stack, axis=0)
        r_PR_mean = np.nanmean(r_PR_stack, axis=0)
        
        # Get mean test accuracy
        test_accs = [r["test_acc_final"] for r in runs if not np.isnan(r["test_acc_final"])]
        test_acc_mean = np.nanmean(test_accs) if test_accs else float("nan")
        
        averaged_trajectories.append({
            "param_mode": param_mode,
            "label_encoding": label_encoding,
            "E_min": E_min_mean,
            "r_PR_min_norm": r_PR_mean,
            "test_acc_final": test_acc_mean,
            "n_seeds": len(runs),
        })
    
    if not averaged_trajectories:
        raise SystemExit("No valid trajectories found after averaging")
    
    print(f"Computed {len(averaged_trajectories)} averaged trajectories")
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get color map for test accuracy
    test_accs_all = [t["test_acc_final"] for t in averaged_trajectories 
                     if not np.isnan(t["test_acc_final"])]
    if test_accs_all:
        acc_min = min(test_accs_all)
        acc_max = max(test_accs_all)
        norm = Normalize(vmin=acc_min, vmax=acc_max)
        cmap = cm.get_cmap("viridis")
    else:
        norm = None
        cmap = None
    
    # Plot each averaged trajectory
    for traj in averaged_trajectories:
        param_mode = traj["param_mode"]
        label_encoding = traj["label_encoding"]
        E_min = traj["E_min"]
        r_PR = traj["r_PR_min_norm"]
        test_acc = traj["test_acc_final"]
        
        # Color: green for NTK, blue for MuP
        color = "tab:green" if param_mode == "ntk" else "tab:blue"
        
        # Alpha based on label_encoding
        alpha = label_encoding_to_alpha(label_encoding)
        
        # Filter out NaN values
        mask = np.isfinite(E_min) & np.isfinite(r_PR)
        if np.sum(mask) < 2:
            continue
        
        plot_E = E_min[mask]
        plot_r = r_PR[mask]
        
        # Plot trajectory
        ax.plot(plot_E, plot_r, color=color, alpha=alpha * 0.8, linewidth=1.5)
        
        # Plot final point as square, colored by test accuracy
        if not np.isnan(test_acc) and norm is not None and cmap is not None:
            final_color = cmap(norm(test_acc))
            ax.scatter(plot_E[-1], plot_r[-1], c=[final_color], s=100, marker='s',
                      edgecolors='k', linewidths=0.5, zorder=10)
        else:
            # Fallback: use trajectory color
            ax.scatter(plot_E[-1], plot_r[-1], c=color, alpha=alpha, s=100, marker='s',
                      edgecolors='k', linewidths=0.5, zorder=10)
    
    ax.set_xlabel("E_min (Energy Minimum)")
    ax.set_ylabel("r_PR_min_norm (Normalized Participation Ratio Minimum)")
    ax.set_title("E_min vs r_PR_min_norm Trajectories: MuP (blue) vs NTK (green)\n"
                "Alpha = label_encoding strength (0.0→0.1, 1.0→1.0), "
                "□ = final point (colored by test accuracy)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.8, 1)
    ax.set_ylim(0, 1)
    
    # Add colorbar for test accuracy
    if norm is not None and cmap is not None:
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("Final Test Accuracy", rotation=270, labelpad=20)
    
    # Create legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='tab:blue', linewidth=3, label='MuP'),
        Line2D([0], [0], color='tab:green', linewidth=3, label='NTK'),
        Line2D([0], [0], color='gray', linewidth=0, label=''),  # spacer
        Line2D([0], [0], color='gray', linewidth=3, alpha=0.1, label='label_encoding=0.0 (α=0.1)'),
        Line2D([0], [0], color='gray', linewidth=3, alpha=0.55, label='label_encoding=0.5 (α=0.55)'),
        Line2D([0], [0], color='gray', linewidth=3, alpha=1.0, label='label_encoding=1.0 (α=1.0)'),
        Line2D([0], [0], color='gray', linewidth=0, label=''),  # spacer
        Line2D([0], [0], marker='s', color='gray', linestyle='None', 
              markersize=10, label='Final point (colored by test accuracy)'),
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=9, framealpha=0.9)
    
    fig.tight_layout()
    output_path = out_dir / "summary_E_min_vs_r_PR_min_norm_label_encoding.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {output_path}")
    
    # Print summary statistics
    print("\nSummary:")
    for traj in sorted(averaged_trajectories, key=lambda x: (x["param_mode"], x["label_encoding"])):
        print(f"  {traj['param_mode']:6s} label_encoding={traj['label_encoding']:.2f} "
              f"(α={label_encoding_to_alpha(traj['label_encoding']):.2f}): "
              f"n_seeds={traj['n_seeds']}, "
              f"test_acc={traj['test_acc_final']:.4f}")


if __name__ == "__main__":
    main()

