"""
Aggregate plots comparing MuP vs Standard vs NTK parameterization runs.

Color scheme:
- Blue for MuP runs
- Red for Standard runs
- Green for NTK runs
- Alpha (opacity) based on width: higher width = higher opacity
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d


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


def safe_nanmean(x: np.ndarray) -> float:
    if np.all(np.isnan(x)):
        return float("nan")
    return float(np.nanmean(x))


def last_finite(arr: np.ndarray) -> float:
    """Return the last finite value in the array, or NaN if none exist."""
    if arr.size == 0:
        return float("nan")
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return float("nan")
    finite_indices = np.where(finite_mask)[0]
    return float(arr[finite_indices[-1]])


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """Apply moving average smoothing to an array."""
    if len(arr) < window:
        return arr
    return uniform_filter1d(arr.astype(float), size=window, mode='nearest')


def get_style_for_run(param_mode: str, width: float, unique_widths: List[float], 
                      is_rich: bool = False) -> Tuple[str, float, Any]:
    """
    Get color, alpha, and line style for a run based on param_mode, width, and lazy/rich mode.
    
    Returns:
        (color, alpha, linestyle) tuple
        - linestyle: "-" (solid) for lazy, or (10, 5) tuple (wide dashes) for rich
    """
    # Color: Blue for MuP, Red for Standard, Green for NTK
    if param_mode == "mup":
        color = "tab:blue"
    elif param_mode == "ntk":
        color = "tab:green"
    else:
        color = "tab:red"
    
    # Alpha based on width: higher width = higher opacity
    # Map width to alpha in range [0.3, 1.0]
    if len(unique_widths) <= 1:
        alpha = 1.0
    else:
        # Sort widths and find position
        sorted_widths = sorted(unique_widths)
        idx = sorted_widths.index(width)
        # Linear interpolation from 0.3 (smallest) to 1.0 (largest)
        alpha = 0.3 + 0.7 * (idx / (len(sorted_widths) - 1))
    
    # Line style: wide dashes for rich, solid for lazy
    # Tuple (dash_length, gap_length) creates wider dashes
    linestyle = (10, 5) if is_rich else "-"
    
    return color, alpha, linestyle


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate MuP vs Standard comparison plots")
    ap.add_argument("--runs_dir", type=str, required=True, 
                    help="Directory containing run subfolders (e.g. runs/mup_fashionmnist2).")
    ap.add_argument("--out_dir", type=str, required=True, 
                    help="Output directory for summary plots.")
    ap.add_argument("--width_key", type=str, default="model.width", 
                    help="Config key for width.")
    ap.add_argument("--param_mode_key", type=str, default="model.param_mode", 
                    help="Config key for param_mode (mup/std/ntk).")
    ap.add_argument("--lr", type=float, default=None,
                    help="Filter runs by learning rate (e.g. --lr 0.01). If not specified, plots all lr values.")
    ap.add_argument("--std", action="store_true",
                    help="Filter to only Standard parameterization runs (compare lazy vs rich within Standard only).")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    run_dirs = [p for p in runs_dir.glob("*") if p.is_dir() and 
                (p / "metrics.csv").exists() and (p / "config.resolved.json").exists()]
    if not run_dirs:
        raise SystemExit(f"No runs found under: {runs_dir}")

    def get_cfg(d: Dict[str, Any], dotted: str) -> Any:
        cur: Any = d
        for k in dotted.split("."):
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    records = []
    for rd in run_dirs:
        cfg = load_json(rd / "config.resolved.json")

        param_mode = get_cfg(cfg, args.param_mode_key)
        if param_mode is None:
            param_mode = "std"  # default
        
        width = float(get_cfg(cfg, args.width_key) or cfg.get("model", {}).get("width", 256))
        lr = float(cfg.get("training", {}).get("lr", float("nan")))
        wd = float(cfg.get("training", {}).get("weight_decay", float("nan")))
        alpha = float(get_cfg(cfg, "model.alpha") or cfg.get("model", {}).get("alpha", float("nan")))
        seed = int(cfg.get("seed", -1))
        
        # Check for label_encoding (rich/lazy mode)
        # First check config, then check run directory name for _rich or _lazy tag
        label_encoding = get_cfg(cfg, "data.label_encoding")
        if label_encoding is None:
            label_encoding = cfg.get("data", {}).get("label_encoding", False)
        # Also check run directory name as fallback
        if label_encoding is None or (isinstance(label_encoding, bool) and not label_encoding):
            run_name = rd.name
            if "_rich" in run_name:
                label_encoding = True
            elif "_lazy" in run_name:
                label_encoding = False
        is_rich = bool(label_encoding) if label_encoding is not None else False

        m = read_metrics_csv(rd / "metrics.csv")
        
        # Summaries (gate-based metrics) - use last_finite to handle sparse measurement
        G_S_train_final = last_finite(m["G_S_train"]) if "G_S_train" in m else float("nan")
        test_acc_final = last_finite(m["test_acc"]) if "test_acc" in m else float("nan")
        G_V_mean = safe_nanmean(m.get("G_V_cka", np.array([np.nan])))
        gate_rank_final = last_finite(m["gate_rank"]) if "gate_rank" in m else float("nan")

        # Summaries (path kernel metrics)
        S_train_final = last_finite(m["S_train"]) if "S_train" in m else float("nan")
        V_cka_mean = safe_nanmean(m.get("V_cka", np.array([np.nan])))
        path_rank_final = last_finite(m["path_rank"]) if "path_rank" in m else float("nan")

        # Effective ranks
        gate_effective_rank_final = last_finite(m["gate_effective_rank"]) if "gate_effective_rank" in m else float("nan")
        path_effective_rank_final = last_finite(m["path_effective_rank"]) if "path_effective_rank" in m else float("nan")
        hidden_effective_rank_final = last_finite(m["hidden_effective_rank"]) if "hidden_effective_rank" in m else float("nan")

        records.append({
            "run_dir": str(rd),
            "param_mode": param_mode,
            "width": width,
            "lr": lr,
            "weight_decay": wd,
            "alpha": alpha,
            "seed": seed,
            "is_rich": is_rich,
            "G_S_train_final": G_S_train_final,
            "test_acc_final": test_acc_final,
            "G_V_cka_mean": G_V_mean,
            "gate_rank_final": gate_rank_final,
            "gate_effective_rank_final": gate_effective_rank_final,
            "S_train_final": S_train_final,
            "V_cka_mean": V_cka_mean,
            "path_rank_final": path_rank_final,
            "path_effective_rank_final": path_effective_rank_final,
            "hidden_effective_rank_final": hidden_effective_rank_final,
            "metrics": m,
        })

    # Filter by learning rate if specified
    if args.lr is not None:
        records = [r for r in records if abs(r["lr"] - args.lr) < 1e-9]
        if not records:
            raise SystemExit(f"No runs found with lr={args.lr}")
        print(f"Filtered to lr={args.lr}")

    # Filter to Standard only if --std flag is set
    if args.std:
        records = [r for r in records if r["param_mode"] == "std"]
        if not records:
            raise SystemExit("No Standard runs found (--std flag set)")
        print(f"Filtered to Standard parameterization only")

    # Get unique widths for alpha calculation
    unique_widths = sorted(set(r["width"] for r in records))
    unique_lrs = sorted(set(r["lr"] for r in records))
    print(f"Found {len(records)} runs with widths: {unique_widths}, lrs: {unique_lrs}")
    print(f"  MuP runs: {sum(1 for r in records if r['param_mode'] == 'mup')}")
    print(f"  Standard runs: {sum(1 for r in records if r['param_mode'] == 'std')}")
    print(f"  NTK runs: {sum(1 for r in records if r['param_mode'] == 'ntk')}")
    print(f"  Lazy runs: {sum(1 for r in records if not r['is_rich'])}")
    print(f"  Rich runs: {sum(1 for r in records if r['is_rich'])}")

    # Save summary json
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "metrics"} for r in records], f, indent=2)

    # Title suffix for plots
    lr_suffix = f" (lr={args.lr})" if args.lr is not None else ""
    std_suffix = " (Standard only)" if args.std else ""
    title_prefix = "Standard: " if args.std else ""

    # ---- Phase scatter: G_V_cka vs G_S_train ----
    def plot_phase_scatter():
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Plot each run
        for r in records:
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            mode_str = "rich" if r["is_rich"] else "lazy"
            ax.scatter(r["G_V_cka_mean"], r["G_S_train_final"], 
                      c=color, alpha=alpha, s=80, edgecolors="k", linewidths=0.5,
                      label=f"{r['param_mode']} w={int(r['width'])} {mode_str}")
        
        ax.set_xlabel("G_V_cka_mean (gate velocity)")
        ax.set_ylabel("G_S_train_final (gate stability)")
        if args.std:
            ax.set_title(f"{title_prefix}Phase space scatter: Lazy (solid) vs Rich (dashed){lr_suffix}{std_suffix}")
        else:
            ax.set_title(f"Phase space scatter: MuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed){lr_suffix}")
        ax.grid(True, alpha=0.3)
        
        # Create custom legend
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / "phase_scatter_mup_vs_std.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'phase_scatter_mup_vs_std.png'}")
    
    plot_phase_scatter()

    # ---- Phase trajectories: G_V_cka vs G_S_train over epochs ----
    def plot_phase_trajectories():
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for r in records:
            m = r["metrics"]
            V = m.get("G_V_cka", np.array([]))
            S = m.get("G_S_train", np.array([]))
            if V.size == 0 or S.size == 0:
                continue
            
            mask = np.isfinite(V) & np.isfinite(S)
            Vp, Sp = V[mask], S[mask]
            if Vp.size < 2:
                continue
            
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            plot_kwargs = {"color": color, "alpha": alpha * 0.8, "linewidth": 1.5}
            if isinstance(linestyle, tuple):
                plot_kwargs["dashes"] = linestyle
            else:
                plot_kwargs["linestyle"] = linestyle
            ax.plot(Vp, Sp, **plot_kwargs)
            # Mark start and end
            ax.scatter(Vp[0], Sp[0], c=color, alpha=alpha, s=30, marker='o', edgecolors='k', linewidths=0.3)
            ax.scatter(Vp[-1], Sp[-1], c=color, alpha=alpha, s=60, marker='s', edgecolors='k', linewidths=0.5)
        
        ax.set_xlabel("G_V_cka (gate velocity)")
        ax.set_ylabel("G_S_train (gate stability)")
        if args.std:
            ax.set_title(f"{title_prefix}Phase trajectories: Lazy (solid) vs Rich (dashed){lr_suffix}{std_suffix}\n○=start, □=end")
        else:
            ax.set_title(f"Phase trajectories: MuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed){lr_suffix}\n○=start, □=end")
        ax.grid(True, alpha=0.3)
        
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / "phase_trajectories_mup_vs_std.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'phase_trajectories_mup_vs_std.png'}")
    
    plot_phase_trajectories()

    # ---- Phase trajectories: gate_effective_rank vs G_S_train ----
    def plot_rank_vs_stability_trajectories():
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for r in records:
            m = r["metrics"]
            R = m.get("gate_effective_rank", np.array([]))
            S = m.get("G_S_train", np.array([]))
            if R.size == 0 or S.size == 0:
                continue
            
            mask = np.isfinite(R) & np.isfinite(S)
            Rp, Sp = R[mask], S[mask]
            if Rp.size < 2:
                continue
            
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            plot_kwargs = {"color": color, "alpha": alpha * 0.8, "linewidth": 1.5}
            if isinstance(linestyle, tuple):
                plot_kwargs["dashes"] = linestyle
            else:
                plot_kwargs["linestyle"] = linestyle
            ax.plot(Rp, Sp, **plot_kwargs)
            ax.scatter(Rp[0], Sp[0], c=color, alpha=alpha, s=30, marker='o', edgecolors='k', linewidths=0.3)
            ax.scatter(Rp[-1], Sp[-1], c=color, alpha=alpha, s=60, marker='s', edgecolors='k', linewidths=0.5)
        
        ax.set_xlabel("Gate Effective Rank")
        ax.set_ylabel("G_S_train (gate stability)")
        if args.std:
            ax.set_title(f"{title_prefix}Rank vs Stability trajectories: Lazy (solid) vs Rich (dashed){lr_suffix}{std_suffix}\n○=start, □=end")
        else:
            ax.set_title(f"Rank vs Stability trajectories: MuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed){lr_suffix}\n○=start, □=end")
        ax.grid(True, alpha=0.3)
        
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / "rank_vs_stability_mup_vs_std.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'rank_vs_stability_mup_vs_std.png'}")
    
    plot_rank_vs_stability_trajectories()

    # ---- Generic trajectory plotting function ----
    def plot_metric_over_epochs(metric_key: str, ylabel: str, title: str, fname: str, 
                                 log_y: bool = False, log1p: bool = False, smooth_window: int = 0):
        """Plot all runs' metric trajectories over epochs."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        for r in records:
            m = r["metrics"]
            if metric_key not in m:
                continue
            vals = m[metric_key]
            if vals.size == 0 or np.all(np.isnan(vals)):
                continue
            
            epochs = m.get("epoch", np.arange(len(vals)))
            mask = np.isfinite(vals)
            
            # Transform values if using log1p
            if log1p:
                plot_vals = 1.0 + vals
                mask = mask & (plot_vals > 0)
            elif log_y:
                plot_vals = vals
                mask = mask & (vals > 0)
            else:
                plot_vals = vals
            
            if np.sum(mask) < 2:
                continue
            
            plot_epochs = epochs[mask]
            plot_y = plot_vals[mask]
            
            if smooth_window > 1 and len(plot_y) >= smooth_window:
                plot_y = moving_average(plot_y, smooth_window)
            
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            plot_kwargs = {"color": color, "alpha": alpha, "linewidth": 1.2}
            if isinstance(linestyle, tuple):
                plot_kwargs["dashes"] = linestyle
            else:
                plot_kwargs["linestyle"] = linestyle
            ax.plot(plot_epochs, plot_y, **plot_kwargs)
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        if args.std:
            ax.set_title(f"{title_prefix}{title}{lr_suffix}{std_suffix}\nLazy (solid) vs Rich (dashed)")
        else:
            ax.set_title(f"{title}{lr_suffix}\nMuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed)")
        ax.grid(True, alpha=0.3)
        
        if log_y or log1p:
            ax.set_yscale("log")
        
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / fname}")

    # Plot all the summary metrics
    plot_metric_over_epochs("test_acc", "Test Accuracy", 
                            "Test Accuracy over Training",
                            "summary_test_acc.png")
    
    plot_metric_over_epochs("train_acc", "Train Accuracy",
                            "Train Accuracy over Training", 
                            "summary_train_acc.png")
    
    plot_metric_over_epochs("ode_coherence", "ODE Coherence",
                            "ODE Coherence over Training",
                            "summary_ode_coherence.png")
    
    plot_metric_over_epochs("ode_remainder", "ODE Remainder (1 + value)",
                            "ODE Remainder over Training (smoothed)",
                            "summary_ode_remainder.png", log1p=True, smooth_window=200)
    
    plot_metric_over_epochs("ode_bottleneck", "ODE Bottleneck",
                            "ODE Bottleneck over Training",
                            "summary_ode_bottleneck.png")
    
    plot_metric_over_epochs("ode_bottleneck_cent", "ODE Bottleneck (Centered)",
                            "ODE Centered Context Bottleneck (β_cent) over Training",
                            "summary_ode_bottleneck_cent.png")
    
    plot_metric_over_epochs("ode_bottleneck_off", "ODE Bottleneck (Off-Diagonal)",
                            "ODE Off-Diagonal Bottleneck (β_off) over Training",
                            "summary_ode_bottleneck_off.png")
    
    plot_metric_over_epochs("ode_bottleneck_norm", "ODE Bottleneck (Normalized)",
                            "ODE Normalized Centered Bottleneck (β_norm) over Training",
                            "summary_ode_bottleneck_norm.png")
    
    # Per-layer normalized bottleneck plots
    plot_metric_over_epochs("ode_bottleneck_norm_0", "ODE Bottleneck Norm Layer 0",
                            "ODE Normalized Bottleneck Layer 0 (β_norm_0) over Training",
                            "summary_ode_bottleneck_norm_layer0.png")
    
    plot_metric_over_epochs("ode_bottleneck_norm_5", "ODE Bottleneck Norm Layer 5",
                            "ODE Normalized Bottleneck Layer 5 (β_norm_5) over Training",
                            "summary_ode_bottleneck_norm_layer5.png")
    
    # Per-layer energy and concentration plots
    plot_metric_over_epochs("ode_context_energy_0", "ODE Context Energy Layer 0",
                            "ODE Context Energy Layer 0 (E_0) over Training",
                            "summary_ode_context_energy_layer0.png")
    
    plot_metric_over_epochs("ode_context_concentration_0", "ODE Context Concentration Layer 0",
                            "ODE Context Concentration Layer 0 (Q_0) over Training",
                            "summary_ode_context_concentration_layer0.png")
    
    # Per-layer context norm plots (for a few representative layers)
    plot_metric_over_epochs("ode_context_norm_0", "ODE Context Norm Layer 0",
                            "ODE Context Norm Layer 0 over Training",
                            "summary_ode_context_norm_layer0.png")
    
    plot_metric_over_epochs("ode_context_norm_cent_0", "ODE Centered Context Norm Layer 0",
                            "ODE Centered Context Norm Layer 0 over Training",
                            "summary_ode_context_norm_cent_layer0.png")
    
    plot_metric_over_epochs("ode_context_norm_off_0", "ODE Off-Diagonal Context Norm Layer 0",
                            "ODE Off-Diagonal Context Norm Layer 0 over Training",
                            "summary_ode_context_norm_off_layer0.png")
    
    plot_metric_over_epochs("ode_mobility_mean", "ODE Mobility (mean)",
                            "ODE Mean Mobility over Training",
                            "summary_ode_mobility_mean.png", log_y=True)
    
    plot_metric_over_epochs("ode_coherence_corr", "ODE Coherence Correlation (γ_corr)",
                            "ODE Coherence Correlation over Training",
                            "summary_ode_coherence_corr.png")
    
    plot_metric_over_epochs("ode_delta_norm", "ODE Delta Norm ||ΔK^G||_F",
                            "ODE Delta Norm over Training",
                            "summary_ode_delta_norm.png", log_y=True)
    
    plot_metric_over_epochs("ode_second_order_frac", "ODE Second-Order Fraction",
                            "ODE Second-Order Fraction over Training",
                            "summary_ode_second_order_frac.png")
    
    # Global kernel energy and participation ratio
    plot_metric_over_epochs("ode_global_energy", "ODE Global Kernel Energy",
                            "ODE Global Kernel Energy (End-to-End Collapse State) over Training",
                            "summary_ode_global_energy.png")
    
    plot_metric_over_epochs("ode_global_energy_off", "ODE Global Kernel Off-Diagonal Energy",
                            "ODE Global Kernel Off-Diagonal Structured Energy over Training",
                            "summary_ode_global_energy_off.png")
    
    plot_metric_over_epochs("ode_r_PR_min_global", "ODE Global Kernel Participation Ratio",
                            "ODE Global Kernel Participation Ratio (r_PR_global) over Training",
                            "summary_ode_r_PR_min_global.png")
    
    plot_metric_over_epochs("ode_r_PR_min_global_norm", "ODE Global Kernel Participation Ratio (Normalized)",
                            "ODE Global Kernel Participation Ratio Normalized (r̃_global) over Training",
                            "summary_ode_r_PR_min_global_norm.png")
    
    # Off-diagonal energy metrics
    plot_metric_over_epochs("ode_E_min_off", "ODE Minimum Off-Diagonal Energy",
                            "ODE Minimum Off-Diagonal Structured Energy (E_min^off) over Training",
                            "summary_ode_E_min_off.png")
    
    # Per-layer off-diagonal energy (layer 0 as example)
    plot_metric_over_epochs("ode_context_energy_off_0", "ODE Off-Diagonal Energy Layer 0",
                            "ODE Off-Diagonal Structured Energy Layer 0 (E_0^off) over Training",
                            "summary_ode_context_energy_off_layer0.png")
    
    # Geometric mean energy metrics (depth-normalized context)
    plot_metric_over_epochs("ode_E_min_geo", "ODE Minimum Geometric Mean Energy",
                            "ODE Minimum Geometric Mean Context Energy (E_min^geo) over Training",
                            "summary_ode_E_min_geo.png")
    
    # Per-layer geometric mean energy (layer 0 as example)
    plot_metric_over_epochs("ode_context_energy_geo_0", "ODE Geometric Mean Energy Layer 0",
                            "ODE Geometric Mean Context Energy Layer 0 (E_0^geo) over Training",
                            "summary_ode_context_energy_geo_layer0.png")
    
    plot_metric_over_epochs("G_S_train", "Gate Stability (G_S_train)",
                            "Gate Stability over Training",
                            "summary_gate_stability.png")
    
    plot_metric_over_epochs("gate_effective_rank", "Gate Effective Rank",
                            "Gate Effective Rank over Training",
                            "summary_gate_effective_rank.png")
    
    # Stability metrics
    plot_metric_over_epochs("G_S_train", "Gate Stability (G_S_train)",
                            "Gate Stability (train) over Training",
                            "summary_gate_stability_train.png")
    
    plot_metric_over_epochs("G_S_test", "Gate Stability (G_S_test)",
                            "Gate Stability (test) over Training",
                            "summary_gate_stability_test.png")
    
    plot_metric_over_epochs("G_S_gap", "Gate Stability Gap",
                            "Gate Stability Gap (train - test) over Training",
                            "summary_gate_stability_gap.png")
    
    # Geometric mean stability metrics
    plot_metric_over_epochs("G_S_geo_train", "Gate Stability Geo (G_S_geo_train)",
                            "Gate Stability (geometric mean, train) over Training",
                            "summary_gate_stability_geo_train.png")
    
    plot_metric_over_epochs("G_S_geo_test", "Gate Stability Geo (G_S_geo_test)",
                            "Gate Stability (geometric mean, test) over Training",
                            "summary_gate_stability_geo_test.png")
    
    plot_metric_over_epochs("G_S_geo_gap", "Gate Stability Geo Gap",
                            "Gate Stability Geo Gap (train - test) over Training",
                            "summary_gate_stability_geo_gap.png")
    
    # Positive vs negative pairs gap
    plot_metric_over_epochs("G_S_geo_pos_train", "Gate Stability Geo Pos (train)",
                            "Gate Stability Geo Positive Pairs (train) over Training",
                            "summary_gate_stability_geo_pos_train.png")
    
    plot_metric_over_epochs("G_S_geo_neg_train", "Gate Stability Geo Neg (train)",
                            "Gate Stability Geo Negative Pairs (train) over Training",
                            "summary_gate_stability_geo_neg_train.png")
    
    plot_metric_over_epochs("G_S_geo_gap_train", "Gate Stability Geo Gap (train)",
                            "Gate Stability Geo Gap: Pos - Neg (train) over Training",
                            "summary_gate_stability_geo_gap_train.png")
    
    plot_metric_over_epochs("G_S_geo_pos_test", "Gate Stability Geo Pos (test)",
                            "Gate Stability Geo Positive Pairs (test) over Training",
                            "summary_gate_stability_geo_pos_test.png")
    
    plot_metric_over_epochs("G_S_geo_neg_test", "Gate Stability Geo Neg (test)",
                            "Gate Stability Geo Negative Pairs (test) over Training",
                            "summary_gate_stability_geo_neg_test.png")
    
    plot_metric_over_epochs("G_S_geo_gap_test", "Gate Stability Geo Gap (test)",
                            "Gate Stability Geo Gap: Pos - Neg (test) over Training",
                            "summary_gate_stability_geo_gap_test.png")
    
    # Comparison: Original vs Geometric Stability
    def plot_stability_comparison():
        """Plot comparison of original (product) vs geometric mean stability."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics_to_compare = [
            ("G_S_train", "G_S_geo_train", "Train", axes[0, 0]),
            ("G_S_test", "G_S_geo_test", "Test", axes[0, 1]),
            ("G_S_gap", "G_S_geo_gap", "Gap (train - test)", axes[1, 0]),
        ]
        
        for orig_key, geo_key, label, ax in metrics_to_compare:
            for r in records:
                m = r["metrics"]
                if orig_key not in m or geo_key not in m:
                    continue
                
                orig_vals = m[orig_key]
                geo_vals = m[geo_key]
                
                if orig_vals.size == 0 or geo_vals.size == 0:
                    continue
                
                epochs = m.get("epoch", np.arange(len(orig_vals)))
                mask = np.isfinite(orig_vals) & np.isfinite(geo_vals)
                
                if np.sum(mask) < 2:
                    continue
                
                plot_epochs = epochs[mask]
                orig_plot = orig_vals[mask]
                geo_plot = geo_vals[mask]
                
                color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
                plot_kwargs = {"alpha": alpha, "linewidth": 1.2}
                if isinstance(linestyle, tuple):
                    plot_kwargs["dashes"] = linestyle
                else:
                    plot_kwargs["linestyle"] = linestyle
                
                # Plot original (product) stability
                ax.plot(plot_epochs, orig_plot, color=color, label=f"{r['param_mode']} product", **plot_kwargs)
                
                # Plot geometric mean stability with dotted line style
                geo_kwargs = plot_kwargs.copy()
                if "dashes" in geo_kwargs:
                    del geo_kwargs["dashes"]
                geo_kwargs["linestyle"] = ":"
                ax.plot(plot_epochs, geo_plot, color=color, label=f"{r['param_mode']} geo", **geo_kwargs)
            
            ax.set_xlabel("Epoch")
            ax.set_ylabel(f"Stability ({label})")
            ax.set_title(f"Original (product) vs Geometric Mean Stability ({label})")
            ax.grid(True, alpha=0.3)
            if label == "Train":
                _create_legend(ax, unique_widths)
        
        # Comparison plot: All bottlenecks together
        ax = axes[1, 1]
        for r in records:
            m = r["metrics"]
            if "ode_bottleneck" not in m or "ode_bottleneck_cent" not in m or "ode_bottleneck_off" not in m or "ode_bottleneck_norm" not in m:
                continue
            
            beta = m["ode_bottleneck"]
            beta_cent = m["ode_bottleneck_cent"]
            beta_off = m["ode_bottleneck_off"]
            beta_norm = m["ode_bottleneck_norm"]
            
            if beta.size == 0 or beta_cent.size == 0 or beta_off.size == 0 or beta_norm.size == 0:
                continue
            
            epochs = m.get("epoch", np.arange(len(beta)))
            mask = np.isfinite(beta) & np.isfinite(beta_cent) & np.isfinite(beta_off) & np.isfinite(beta_norm)
            
            if np.sum(mask) < 2:
                continue
            
            plot_epochs = epochs[mask]
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            base_kwargs = {"alpha": alpha, "linewidth": 1.2, "color": color}
            
            # Create separate kwargs for each bottleneck line
            beta_kwargs = base_kwargs.copy()
            if isinstance(linestyle, tuple):
                beta_kwargs["dashes"] = linestyle
            else:
                beta_kwargs["linestyle"] = linestyle
            
            beta_cent_kwargs = base_kwargs.copy()
            if "dashes" in beta_cent_kwargs:
                del beta_cent_kwargs["dashes"]
            beta_cent_kwargs["linestyle"] = "--"
            
            beta_off_kwargs = base_kwargs.copy()
            if "dashes" in beta_off_kwargs:
                del beta_off_kwargs["dashes"]
            beta_off_kwargs["linestyle"] = "-."
            
            beta_norm_kwargs = base_kwargs.copy()
            if "dashes" in beta_norm_kwargs:
                del beta_norm_kwargs["dashes"]
            beta_norm_kwargs["linestyle"] = ":"
            
            ax.plot(plot_epochs, beta[mask], label="β (original)", **beta_kwargs)
            ax.plot(plot_epochs, beta_cent[mask], label="β_cent", **beta_cent_kwargs)
            ax.plot(plot_epochs, beta_off[mask], label="β_off", **beta_off_kwargs)
            ax.plot(plot_epochs, beta_norm[mask], label="β_norm", **beta_norm_kwargs)
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Bottleneck Value")
        ax.set_title("All Bottleneck Metrics Comparison")
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        
        fig.tight_layout()
        fig.savefig(out_dir / "summary_stability_bottleneck_comparison.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'summary_stability_bottleneck_comparison.png'}")
    
    plot_stability_comparison()
    
    plot_metric_over_epochs("S_train", "Path Stability (S_train)",
                            "Full Path Stability (train) over Training",
                            "summary_path_stability_train.png")
    
    plot_metric_over_epochs("S_test", "Path Stability (S_test)",
                            "Full Path Stability (test) over Training",
                            "summary_path_stability_test.png")
    
    plot_metric_over_epochs("S_gap", "Path Stability Gap",
                            "Path Stability Gap (train - test) over Training",
                            "summary_path_stability_gap.png")
    
    plot_metric_over_epochs("hidden_effective_rank", "Hidden Effective Rank",
                            "Hidden Effective Rank over Training",
                            "summary_hidden_effective_rank.png", log_y=True)
    
    plot_metric_over_epochs("H_V_cka", "Hidden Velocity (H_V_cka)",
                            "Hidden Kernel Velocity over Training",
                            "summary_hidden_velocity.png", log_y=True)
    
    plot_metric_over_epochs("G_V_cka", "Gate Velocity (G_V_cka)",
                            "Gate Kernel Velocity over Training",
                            "summary_gate_velocity.png", log_y=True)
    
    plot_metric_over_epochs("V_cka", "Path Kernel Velocity (V_cka)",
                            "Path Kernel Velocity over Training",
                            "summary_path_velocity.png", log_y=True)
    
    plot_metric_over_epochs("train_loss", "Train Loss",
                            "Train Loss over Training",
                            "summary_train_loss.png", log_y=True)
    
    plot_metric_over_epochs("test_loss", "Test Loss",
                            "Test Loss over Training",
                            "summary_test_loss.png", log_y=True)
    
    # Gate flips
    plot_metric_over_epochs("gate_flips_total", "Total Gate Flips",
                            "Total Gate Flips over Training",
                            "summary_gate_flips_total.png")
    
    plot_metric_over_epochs("gate_flips_per_sample", "Gate Flips per Sample",
                            "Gate Flips per Sample over Training",
                            "summary_gate_flips_per_sample.png")
    
    plot_metric_over_epochs("gate_flip_rate", "Gate Flip Rate",
                            "Gate Flip Rate over Training",
                            "summary_gate_flip_rate.png")

    # Gate KTA metrics
    plot_metric_over_epochs("G_KTA_train", "Gate KTA (train)",
                            "Gate KTA Train over Training",
                            "summary_gate_kta_train.png")
    
    plot_metric_over_epochs("G_KTA_test", "Gate KTA (test)",
                            "Gate KTA Test over Training",
                            "summary_gate_kta_test.png")
    
    plot_metric_over_epochs("H_KTA_train", "Hidden KTA (train)",
                            "Hidden KTA Train over Training",
                            "summary_hidden_kta_train.png")
    
    plot_metric_over_epochs("H_KTA_test", "Hidden KTA (test)",
                            "Hidden KTA Test over Training",
                            "summary_hidden_kta_test.png")
    
    plot_metric_over_epochs("P_KTA_train", "Path KTA (train)",
                            "Path KTA Train over Training",
                            "summary_path_kta_train.png")
    
    plot_metric_over_epochs("P_KTA_test", "Path KTA (test)",
                            "Path KTA Test over Training",
                            "summary_path_kta_test.png")

    # Gate ranks
    plot_metric_over_epochs("gate_rank", "Gate Rank",
                            "Gate Rank over Training",
                            "summary_gate_rank.png")
    
    plot_metric_over_epochs("hidden_rank", "Hidden Rank",
                            "Hidden Rank over Training",
                            "summary_hidden_rank.png")
    
    plot_metric_over_epochs("path_rank", "Path Rank",
                            "Path Rank over Training",
                            "summary_path_rank.png")
    
    plot_metric_over_epochs("path_effective_rank", "Path Effective Rank",
                            "Path Effective Rank over Training",
                            "summary_path_effective_rank.png")

    # Gate readout / probing metrics
    plot_metric_over_epochs("gate_readout_acc", "Gate Readout Accuracy",
                            "Gate Readout Accuracy over Training",
                            "summary_gate_readout_acc.png")
    
    plot_metric_over_epochs("gate_readout_train_acc", "Gate Readout Train Accuracy",
                            "Gate Readout Train Accuracy over Training",
                            "summary_gate_readout_train_acc.png")
    
    plot_metric_over_epochs("gate_probe_frac_active", "Gate Probe Fraction Active",
                            "Gate Probe Fraction Active over Training",
                            "summary_gate_probe_frac_active.png")
    
    plot_metric_over_epochs("gate_hamming_gap", "Gate Hamming Gap",
                            "Gate Hamming Gap over Training",
                            "summary_gate_hamming_gap.png")
    
    plot_metric_over_epochs("gate_nn_acc", "Gate NN Accuracy",
                            "Gate Nearest-Neighbor Accuracy over Training",
                            "summary_gate_nn_acc.png")
    
    plot_metric_over_epochs("gate_within_class_hamming", "Gate Within-Class Hamming",
                            "Gate Within-Class Hamming Distance over Training",
                            "summary_gate_within_class_hamming.png")
    
    plot_metric_over_epochs("gate_between_class_hamming", "Gate Between-Class Hamming",
                            "Gate Between-Class Hamming Distance over Training",
                            "summary_gate_between_class_hamming.png")

    # Higher-order (HO) decomposition metrics
    plot_metric_over_epochs("ho_rho_1", "HO ρ₁ (linear)",
                            "Higher-Order Linear Component (ρ₁) over Training",
                            "summary_ho_rho_1.png")
    
    plot_metric_over_epochs("ho_rho_2", "HO ρ₂ (pairwise)",
                            "Higher-Order Pairwise Component (ρ₂) over Training",
                            "summary_ho_rho_2.png")
    
    plot_metric_over_epochs("ho_rho_higher", "HO ρ_higher (remainder)",
                            "Higher-Order Remainder (ρ_higher) over Training",
                            "summary_ho_rho_higher.png")
    
    plot_metric_over_epochs("ho_mean_alignment", "HO Mean Alignment",
                            "Higher-Order Mean Alignment over Training",
                            "summary_ho_mean_alignment.png")
    
    plot_metric_over_epochs("ho_frac_neg_alignment", "HO Fraction Negative Alignment",
                            "Higher-Order Fraction Negative Alignment over Training",
                            "summary_ho_frac_neg_alignment.png")
    
    plot_metric_over_epochs("ho_kta_linear", "HO KTA Linear",
                            "Higher-Order KTA (Linear) over Training",
                            "summary_ho_kta_linear.png")
    
    plot_metric_over_epochs("ho_interaction_dominance", "HO Interaction Dominance (D_max)",
                            "Higher-Order Interaction Dominance over Training",
                            "summary_ho_interaction_dominance.png")
    
    plot_metric_over_epochs("ho_effective_num_pairs", "HO Effective Number of Pairs (N_eff)",
                            "Higher-Order Effective Number of Pairs over Training",
                            "summary_ho_effective_num_pairs.png")

    # Tau / Grokking metrics
    plot_metric_over_epochs("tau", "τ (Grokking Score)",
                            "Grokking Score (τ) over Training",
                            "summary_tau.png")
    
    plot_metric_over_epochs("tau_signed", "τ Signed",
                            "Signed Grokking Score over Training",
                            "summary_tau_signed.png")
    
    plot_metric_over_epochs("tau_abs", "τ Absolute",
                            "Absolute Grokking Score over Training",
                            "summary_tau_abs.png")
    
    plot_metric_over_epochs("tau_kta_gate", "τ KTA Gate",
                            "Grokking τ (KTA Gate) over Training",
                            "summary_tau_kta_gate.png")
    
    plot_metric_over_epochs("tau_kta_path", "τ KTA Path",
                            "Grokking τ (KTA Path) over Training",
                            "summary_tau_kta_path.png")

    # Shapley decomposition metrics
    plot_metric_over_epochs("shap_phi_W", "Shapley φ_W (Weights)",
                            "Shapley φ_W (Weight Contribution) over Training",
                            "summary_shap_phi_w.png")
    
    plot_metric_over_epochs("shap_phi_G", "Shapley φ_G (Gates)",
                            "Shapley φ_G (Gate Contribution) over Training",
                            "summary_shap_phi_g.png")
    
    plot_metric_over_epochs("shap_interaction", "Shapley Interaction",
                            "Shapley Interaction over Training",
                            "summary_shap_interaction.png")
    
    plot_metric_over_epochs("shap_synergy", "Shapley Synergy",
                            "Shapley Synergy over Training",
                            "summary_shap_synergy.png")
    
    plot_metric_over_epochs("shap_gate_share", "Shapley Gate Share",
                            "Shapley Gate Share over Training",
                            "summary_shap_gate_share.png")
    
    plot_metric_over_epochs("shap_gate_share_abs", "Shapley Gate Share (abs)",
                            "Shapley Gate Share (absolute) over Training",
                            "summary_shap_gate_share_abs.png")
    
    plot_metric_over_epochs("shap_total_improvement", "Shapley Total Improvement",
                            "Shapley Total Improvement over Training",
                            "summary_shap_total_improvement.png")

    # Swap experiment metrics
    plot_metric_over_epochs("swap_E_G", "Swap E_G (Gate Error)",
                            "Swap Experiment Gate Error over Training",
                            "summary_swap_e_g.png")
    
    plot_metric_over_epochs("swap_E_W", "Swap E_W (Weight Error)",
                            "Swap Experiment Weight Error over Training",
                            "summary_swap_e_w.png")
    
    plot_metric_over_epochs("swap_relative_E_G", "Swap Relative E_G",
                            "Swap Experiment Relative Gate Error over Training",
                            "summary_swap_relative_e_g.png")

    # PAV metrics
    plot_metric_over_epochs("pav_path_train", "PAV Path (train)",
                            "PAV Path (train) over Training",
                            "summary_pav_path_train.png")
    
    plot_metric_over_epochs("pav_gate_train", "PAV Gate (train)",
                            "PAV Gate (train) over Training",
                            "summary_pav_gate_train.png")
    
    plot_metric_over_epochs("pav_path_test", "PAV Path (test)",
                            "PAV Path (test) over Training",
                            "summary_pav_path_test.png")
    
    plot_metric_over_epochs("pav_gate_test", "PAV Gate (test)",
                            "PAV Gate (test) over Training",
                            "summary_pav_gate_test.png")

    # RBA metrics
    plot_metric_over_epochs("rba_path_train", "RBA Path (train)",
                            "RBA Path (train) over Training",
                            "summary_rba_path_train.png")
    
    plot_metric_over_epochs("rba_gate_train", "RBA Gate (train)",
                            "RBA Gate (train) over Training",
                            "summary_rba_gate_train.png")
    
    plot_metric_over_epochs("rba_path_train_overlap", "RBA Path Overlap (train)",
                            "RBA Path Overlap (train) over Training",
                            "summary_rba_path_train_overlap.png")
    
    plot_metric_over_epochs("rba_gate_train_overlap", "RBA Gate Overlap (train)",
                            "RBA Gate Overlap (train) over Training",
                            "summary_rba_gate_train_overlap.png")

    # ODE layer-wise metrics (plot layer 0 and layer 5 as examples)
    plot_metric_over_epochs("ode_mobility_0", "ODE Mobility Layer 0",
                            "ODE Mobility Layer 0 over Training",
                            "summary_ode_mobility_layer0.png", log_y=True)
    
    plot_metric_over_epochs("ode_mobility_5", "ODE Mobility Layer 5",
                            "ODE Mobility Layer 5 over Training",
                            "summary_ode_mobility_layer5.png", log_y=True)
    
    plot_metric_over_epochs("ode_contribution_0", "ODE Contribution Layer 0",
                            "ODE Contribution Layer 0 over Training",
                            "summary_ode_contribution_layer0.png")
    
    plot_metric_over_epochs("ode_contribution_5", "ODE Contribution Layer 5",
                            "ODE Contribution Layer 5 over Training",
                            "summary_ode_contribution_layer5.png")
    
    # Additional per-layer context norm plots
    plot_metric_over_epochs("ode_context_norm_5", "ODE Context Norm Layer 5",
                            "ODE Context Norm Layer 5 over Training",
                            "summary_ode_context_norm_layer5.png")
    
    plot_metric_over_epochs("ode_context_norm_cent_5", "ODE Centered Context Norm Layer 5",
                            "ODE Centered Context Norm Layer 5 over Training",
                            "summary_ode_context_norm_cent_layer5.png")
    
    plot_metric_over_epochs("ode_context_norm_off_5", "ODE Off-Diagonal Context Norm Layer 5",
                            "ODE Off-Diagonal Context Norm Layer 5 over Training",
                            "summary_ode_context_norm_off_layer5.png")

    # ---- Reynolds Number plot ----
    def plot_reynolds_number(smooth_window: int = 10):
        """
        Plot Topological Reynolds Number: Re_topo = (γ / ρ) × μ
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        
        for r in records:
            m = r["metrics"]
            if "ode_coherence" not in m or "ode_remainder" not in m or "ode_mobility_mean" not in m:
                continue
            
            coherence = m["ode_coherence"]
            chaos = m["ode_remainder"]
            mobility = m["ode_mobility_mean"]
            
            if coherence.size == 0 or chaos.size == 0 or mobility.size == 0:
                continue
            
            eps = 1e-12
            re_topo = (coherence / (np.abs(chaos) + eps)) * mobility
            
            if np.all(np.isnan(re_topo)):
                continue
            
            epochs = m.get("epoch", np.arange(len(re_topo)))
            mask = np.isfinite(re_topo) & (re_topo > 0)
            
            if np.sum(mask) < 2:
                continue
            
            plot_epochs = epochs[mask]
            plot_y = re_topo[mask]
            
            if smooth_window > 1 and len(plot_y) >= smooth_window:
                plot_y = moving_average(plot_y, smooth_window)
            
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            plot_kwargs = {"color": color, "alpha": alpha, "linewidth": 1.2}
            if isinstance(linestyle, tuple):
                plot_kwargs["dashes"] = linestyle
            else:
                plot_kwargs["linestyle"] = linestyle
            ax.plot(plot_epochs, plot_y, **plot_kwargs)
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$Re_{topo} = \frac{\gamma}{\rho} \times \mu$")
        if args.std:
            ax.set_title(f"{title_prefix}Topological Reynolds Number: Lazy (solid) vs Rich (dashed){lr_suffix}{std_suffix}")
        else:
            ax.set_title(f"Topological Reynolds Number: MuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed){lr_suffix}")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / "summary_reynolds_number.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'summary_reynolds_number.png'}")
    
    plot_reynolds_number(smooth_window=10)

    # ---- Circuit Lambda plot ----
    def plot_circuit_lambda(smooth_window: int = 10):
        """
        Plot Circuit Lambda: Λ = (ρ₁ + ρ₂) / (ρ_higher + ε) × tanh(μ)
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        
        has_data = False
        for r in records:
            m = r["metrics"]
            if "ho_rho_1" not in m or "ho_rho_2" not in m or "ho_rho_higher" not in m or "ode_mobility_mean" not in m:
                continue
            
            rho_1 = m["ho_rho_1"]
            rho_2 = m["ho_rho_2"]
            rho_higher = m["ho_rho_higher"]
            mobility = m["ode_mobility_mean"]
            
            if rho_1.size == 0 or rho_2.size == 0 or rho_higher.size == 0 or mobility.size == 0:
                continue
            
            eps = 1e-12
            signal = rho_1 + rho_2
            noise = rho_higher + eps
            lambda_t = (signal / noise) * np.tanh(mobility)
            
            if np.all(np.isnan(lambda_t)):
                continue
            
            epochs = m.get("epoch", np.arange(len(lambda_t)))
            mask = np.isfinite(lambda_t) & (lambda_t > 0)
            
            if np.sum(mask) < 2:
                continue
            
            has_data = True
            plot_epochs = epochs[mask]
            plot_y = lambda_t[mask]
            
            if smooth_window > 1 and len(plot_y) >= smooth_window:
                plot_y = moving_average(plot_y, smooth_window)
            
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            plot_kwargs = {"color": color, "alpha": alpha, "linewidth": 1.2}
            if isinstance(linestyle, tuple):
                plot_kwargs["dashes"] = linestyle
            else:
                plot_kwargs["linestyle"] = linestyle
            ax.plot(plot_epochs, plot_y, **plot_kwargs)
        
        if not has_data:
            print("No valid runs for Circuit Lambda plot (missing higher-order ODE metrics)")
            plt.close(fig)
            return
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\Lambda = \frac{\rho_1 + \rho_2}{\rho_{higher} + \epsilon} \times \tanh(\mu)$")
        if args.std:
            ax.set_title(f"{title_prefix}Circuit Lambda: Lazy (solid) vs Rich (dashed){lr_suffix}{std_suffix}")
        else:
            ax.set_title(f"Circuit Lambda: MuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed){lr_suffix}")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / "summary_circuit_lambda.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'summary_circuit_lambda.png'}")
    
    plot_circuit_lambda(smooth_window=10)

    # ---- E_min vs r_PR_min_norm trajectory plot ----
    def plot_E_min_vs_r_PR_min_norm():
        """
        Plot trajectories in the (E_min, r_PR_min_norm) plane.
        X-axis: E_min (Energy minimum across layers)
        Y-axis: r_PR_min_norm (Normalized participation ratio minimum)
        Color-coded by test error: starts blue (high error) and transitions to green/red (low error) as grokking occurs.
        Creates a grid of subplots, one for each (alpha, wd) combination.
        """
        # Get unique alpha and wd values
        unique_alpha = sorted(set(r["alpha"] for r in records if np.isfinite(r["alpha"])))
        unique_wd = sorted(set(r["weight_decay"] for r in records if np.isfinite(r["weight_decay"])))
        
        if not unique_alpha or not unique_wd:
            print("Warning: No valid alpha or wd values found, skipping grid plot")
            return
        
        n_rows = len(unique_wd)
        n_cols = len(unique_alpha)
        
        fig_w = max(12, 3.5 * n_cols)
        fig_h = max(10, 3.0 * n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
        
        # Use a colormap that transitions from blue (high error) to green (low error)
        try:
            cmap = plt.colormaps['viridis']
        except (AttributeError, KeyError):
            cmap = plt.cm.get_cmap('viridis')
        
        # First pass: find global axis limits
        global_E_min, global_E_max = np.inf, -np.inf
        global_r_min, global_r_max = np.inf, -np.inf
        for r in records:
            m = r["metrics"]
            if "ode_E_min" not in m or "ode_r_PR_min_norm" not in m:
                continue
            E_min = m["ode_E_min"]
            r_PR_min_norm = m["ode_r_PR_min_norm"]
            if E_min.size == 0 or r_PR_min_norm.size == 0:
                continue
            mask = np.isfinite(E_min) & np.isfinite(r_PR_min_norm)
            if np.sum(mask) > 0:
                global_E_min = min(global_E_min, np.min(E_min[mask]))
                global_E_max = max(global_E_max, np.max(E_min[mask]))
                global_r_min = min(global_r_min, np.min(r_PR_min_norm[mask]))
                global_r_max = max(global_r_max, np.max(r_PR_min_norm[mask]))
        
        # Add small margin
        E_margin = (global_E_max - global_E_min) * 0.05 if np.isfinite(global_E_max - global_E_min) else 0.1
        r_margin = (global_r_max - global_r_min) * 0.05 if np.isfinite(global_r_max - global_r_min) else 0.1
        
        for i_wd, wd in enumerate(unique_wd):
            for j_a, alpha_val in enumerate(unique_alpha):
                ax = axes[i_wd][j_a]
                
                # Filter records for this (alpha, wd) combination
                cell_records = [r for r in records if 
                               np.isfinite(r["alpha"]) and np.isfinite(r["weight_decay"]) and
                               abs(r["alpha"] - alpha_val) < 1e-9 and 
                               abs(r["weight_decay"] - wd) < 1e-9]
                
                for r in cell_records:
                    m = r["metrics"]
                    if "ode_E_min" not in m or "ode_r_PR_min_norm" not in m:
                        continue
                    
                    E_min = m["ode_E_min"]
                    r_PR_min_norm = m["ode_r_PR_min_norm"]
                    
                    if E_min.size == 0 or r_PR_min_norm.size == 0:
                        continue
                    
                    epochs = m.get("epoch", np.arange(len(E_min)))
                    mask = np.isfinite(E_min) & np.isfinite(r_PR_min_norm)
                    
                    if np.sum(mask) < 2:
                        continue
                    
                    plot_E = E_min[mask]
                    plot_r = r_PR_min_norm[mask]
                    plot_epochs = epochs[mask]
                    
                    # Get test error for color coding
                    if "test_acc" in m:
                        test_vals = m["test_acc"][mask]
                        if np.any(np.isfinite(test_vals)):
                            test_acc_min = np.nanmin(test_vals)
                            test_acc_max = np.nanmax(test_vals)
                            if test_acc_max > test_acc_min:
                                test_error_norm = (test_vals - test_acc_min) / (test_acc_max - test_acc_min)
                            else:
                                test_error_norm = np.zeros_like(test_vals)
                        else:
                            test_error_norm = np.zeros_like(test_vals)
                    elif "test_loss" in m:
                        test_vals = m["test_loss"][mask]
                        if np.any(np.isfinite(test_vals)):
                            test_loss_min = np.nanmin(test_vals)
                            test_loss_max = np.nanmax(test_vals)
                            if test_loss_max > test_loss_min:
                                test_error_norm = 1.0 - (test_vals - test_loss_min) / (test_loss_max - test_loss_min)
                            else:
                                test_error_norm = np.ones_like(test_vals)
                        else:
                            test_error_norm = np.ones_like(test_vals)
                    else:
                        test_error_norm = np.zeros_like(plot_E)
                    
                    # Get base style for linestyle (lazy/rich)
                    _, alpha_opacity, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
                    
                    # Plot trajectory with color coding based on test error
                    for i in range(len(plot_E) - 1):
                        if not (np.isfinite(plot_E[i]) and np.isfinite(plot_E[i+1]) and 
                                np.isfinite(plot_r[i]) and np.isfinite(plot_r[i+1])):
                            continue
                        
                        color_val = test_error_norm[i] if i < len(test_error_norm) else 0.0
                        segment_color = cmap(color_val)
                        segment_color = (*segment_color[:3], alpha_opacity * 0.8)
                        
                        plot_kwargs = {"color": segment_color, "linewidth": 1.5}
                        if isinstance(linestyle, tuple):
                            plot_kwargs["dashes"] = linestyle
                        else:
                            plot_kwargs["linestyle"] = linestyle
                        
                        ax.plot([plot_E[i], plot_E[i+1]], [plot_r[i], plot_r[i+1]], **plot_kwargs)
                    
                    # Mark start and end
                    start_color = cmap(test_error_norm[0] if len(test_error_norm) > 0 else 0.0)
                    end_color = cmap(test_error_norm[-1] if len(test_error_norm) > 0 else 0.0)
                    ax.scatter(plot_E[0], plot_r[0], c=[start_color], alpha=alpha_opacity, s=30, marker='o', 
                              edgecolors='k', linewidths=0.3)
                    ax.scatter(plot_E[-1], plot_r[-1], c=[end_color], alpha=alpha_opacity, s=60, marker='s', 
                              edgecolors='k', linewidths=0.5)
                
                # Set axis limits
                if np.isfinite(global_E_min) and np.isfinite(global_E_max):
                    ax.set_xlim(global_E_min - E_margin, global_E_max + E_margin)
                if np.isfinite(global_r_min) and np.isfinite(global_r_max):
                    ax.set_ylim(global_r_min - r_margin, global_r_max + r_margin)
                
                # Set labels and title
                if i_wd == n_rows - 1:
                    ax.set_xlabel("E_min (Energy Minimum)")
                if j_a == 0:
                    ax.set_ylabel(f"wd={wd:g}\nr_PR_min_norm")
                ax.set_title(f"alpha={alpha_val:g}, wd={wd:g}")
                ax.grid(True, alpha=0.3)
        
        plt.suptitle("E_min vs r_PR_min_norm Trajectories: Color = Test Error (Blue=High, Green=Low)\n○=start, □=end", 
                     fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 0.97, 0.95])
        
        # Add colorbar on the right side
        cbar_ax = fig.add_axes([0.98, 0.15, 0.02, 0.7])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label('Test Error (Normalized): Blue=High Error, Green=Low Error', rotation=270, labelpad=20)
        
        fig.savefig(out_dir / "summary_E_min_vs_r_PR_min_norm.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'summary_E_min_vs_r_PR_min_norm.png'}")
    
    plot_E_min_vs_r_PR_min_norm()

    # ---- Global kernel energy vs r_PR_min_global_norm trajectory plot ----
    def plot_global_energy_vs_r_PR_min_global_norm():
        """
        Plot trajectories in the (ode_global_energy, ode_r_PR_min_global_norm) plane.
        X-axis: ode_global_energy (Global kernel energy - end-to-end collapse state)
        Y-axis: ode_r_PR_min_global_norm (Normalized global kernel participation ratio)
        Colored by param_mode (MuP/Standard/NTK) and linestyle by lazy/rich.
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for r in records:
            m = r["metrics"]
            if "ode_global_energy" not in m or "ode_r_PR_min_global_norm" not in m:
                continue
            
            E_global = m["ode_global_energy"]
            r_PR_global_norm = m["ode_r_PR_min_global_norm"]
            
            if E_global.size == 0 or r_PR_global_norm.size == 0:
                continue
            
            epochs = m.get("epoch", np.arange(len(E_global)))
            mask = np.isfinite(E_global) & np.isfinite(r_PR_global_norm)
            
            if np.sum(mask) < 2:
                continue
            
            plot_E = E_global[mask]
            plot_r = r_PR_global_norm[mask]
            plot_epochs = epochs[mask]
            
            color, alpha, linestyle = get_style_for_run(r["param_mode"], r["width"], unique_widths, r["is_rich"])
            plot_kwargs = {"color": color, "alpha": alpha * 0.8, "linewidth": 1.5}
            if isinstance(linestyle, tuple):
                plot_kwargs["dashes"] = linestyle
            else:
                plot_kwargs["linestyle"] = linestyle
            
            # Plot trajectory
            ax.plot(plot_E, plot_r, **plot_kwargs)
            
            # Mark start and end
            ax.scatter(plot_E[0], plot_r[0], c=color, alpha=alpha, s=30, marker='o', 
                      edgecolors='k', linewidths=0.3)
            ax.scatter(plot_E[-1], plot_r[-1], c=color, alpha=alpha, s=60, marker='s', 
                      edgecolors='k', linewidths=0.5)
        
        ax.set_xlabel("Global Kernel Energy (E_global)")
        ax.set_ylabel("Global Kernel Participation Ratio Normalized (r̃_global)")
        if args.std:
            ax.set_title(f"{title_prefix}Global Kernel Energy vs Participation Ratio Trajectories: Lazy (solid) vs Rich (dashed){lr_suffix}{std_suffix}\n○=start, □=end")
        else:
            ax.set_title(f"Global Kernel Energy vs Participation Ratio Trajectories: MuP (blue) vs Standard (red) vs NTK (green), Lazy (solid) vs Rich (dashed){lr_suffix}\n○=start, □=end")
        ax.grid(True, alpha=0.3)
        
        _create_legend(ax, unique_widths)
        
        fig.tight_layout()
        fig.savefig(out_dir / "summary_global_energy_vs_r_PR_min_global_norm.png", dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / 'summary_global_energy_vs_r_PR_min_global_norm.png'}")
    
    plot_global_energy_vs_r_PR_min_global_norm()

    print(f"\nAll plots saved to: {out_dir}")


def _create_legend(ax, unique_widths: List[float]):
    """Create a custom legend showing color (param_mode), alpha (width), and linestyle (lazy/rich) mapping."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    
    legend_elements = []
    
    # Add param_mode colors
    legend_elements.append(Line2D([0], [0], color='tab:blue', linewidth=3, label='MuP'))
    legend_elements.append(Line2D([0], [0], color='tab:red', linewidth=3, label='Standard'))
    legend_elements.append(Line2D([0], [0], color='tab:green', linewidth=3, label='NTK'))
    
    # Add lazy/rich linestyles
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=0, label=''))  # spacer
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=2, linestyle='-', label='Lazy (solid)'))
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=2, dashes=(10, 5), label='Rich (dashed)'))
    
    # Add width alphas
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=0, label=''))  # spacer
    for w in unique_widths:
        _, alpha, _ = get_style_for_run("mup", w, unique_widths, False)
        legend_elements.append(
            Line2D([0], [0], color='gray', linewidth=3, alpha=alpha, 
                   label=f'width={int(w)}')
        )
    
    ax.legend(handles=legend_elements, loc='best', fontsize=9, framealpha=0.9)


def _create_legend_simple(ax, unique_widths: List[float]):
    """Create a simplified legend showing linestyle (lazy/rich) and width (alpha) mapping."""
    from matplotlib.lines import Line2D
    
    legend_elements = []
    
    # Add lazy/rich linestyles
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=2, linestyle='-', label='Lazy (solid)'))
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=2, dashes=(10, 5), label='Rich (dashed)'))
    
    # Add width alphas
    legend_elements.append(Line2D([0], [0], color='gray', linewidth=0, label=''))  # spacer
    for w in unique_widths:
        _, alpha, _ = get_style_for_run("mup", w, unique_widths, False)
        legend_elements.append(
            Line2D([0], [0], color='gray', linewidth=3, alpha=alpha, 
                   label=f'width={int(w)}')
        )
    
    ax.legend(handles=legend_elements, loc='best', fontsize=9, framealpha=0.9)


if __name__ == "__main__":
    main()

