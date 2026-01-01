"""
Aggregate and plot metrics from Transformer grokking experiments.
Similar to aggregate_grid.py but adapted for transformer runs.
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


def _norm01(vals: List[float]) -> List[float]:
    v = np.array(vals, dtype=np.float64)
    mn = np.nanmin(v)
    mx = np.nanmax(v)
    if not np.isfinite(mn) or not np.isfinite(mx) or mx - mn < 1e-12:
        return [0.5 for _ in vals]
    return list((v - mn) / (mx - mn))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=str, required=True, help="Directory containing run subfolders.")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for summary plots.")
    ap.add_argument("--d_model_key", type=str, default="model.d_model", help="Config key for d_model.")
    ap.add_argument("--wd_key", type=str, default="training.weight_decay", help="Config key for weight_decay.")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    run_dirs = [p for p in runs_dir.glob("*") if p.is_dir() and (p / "metrics.csv").exists() and (p / "config.resolved.json").exists()]
    if not run_dirs:
        raise SystemExit(f"No runs found under: {runs_dir}")

    records = []
    for rd in run_dirs:
        cfg = load_json(rd / "config.resolved.json")

        def get_cfg(d: Dict[str, Any], dotted: str) -> Any:
            cur: Any = d
            for k in dotted.split("."):
                if not isinstance(cur, dict) or k not in cur:
                    return None
                cur = cur[k]
            return cur

        d_model = float(get_cfg(cfg, args.d_model_key) or cfg.get("model", {}).get("d_model", float("nan")))
        wd = float(get_cfg(cfg, args.wd_key) or cfg.get("training", {}).get("weight_decay", float("nan")))
        seed = int(cfg.get("seed", -1))

        m = read_metrics_csv(rd / "metrics.csv")
        
        # Summaries
        G_S_train_final = last_finite(m["G_S_train"]) if "G_S_train" in m else float("nan")
        test_acc_final = last_finite(m["test_acc"]) if "test_acc" in m else float("nan")
        G_V_mean = safe_nanmean(m.get("G_V_cka", np.array([np.nan])))
        gate_rank_final = last_finite(m["gate_rank"]) if "gate_rank" in m else float("nan")
        gate_effective_rank_final = last_finite(m["gate_effective_rank"]) if "gate_effective_rank" in m else float("nan")
        
        S_train_final = last_finite(m["S_train"]) if "S_train" in m else float("nan")
        V_cka_mean = safe_nanmean(m.get("V_cka", np.array([np.nan])))
        path_rank_final = last_finite(m["path_rank"]) if "path_rank" in m else float("nan")
        path_effective_rank_final = last_finite(m["path_effective_rank"]) if "path_effective_rank" in m else float("nan")
        hidden_effective_rank_final = last_finite(m["hidden_effective_rank"]) if "hidden_effective_rank" in m else float("nan")
        
        G_S_geo_train_final = last_finite(m["G_S_geo_train"]) if "G_S_geo_train" in m else float("nan")
        G_S_geo_gap_final = last_finite(m["G_S_geo_gap"]) if "G_S_geo_gap" in m else float("nan")
        
        ode_bottleneck_cent_final = last_finite(m["ode_bottleneck_cent"]) if "ode_bottleneck_cent" in m else float("nan")
        ode_bottleneck_off_final = last_finite(m["ode_bottleneck_off"]) if "ode_bottleneck_off" in m else float("nan")
        ode_bottleneck_norm_final = last_finite(m["ode_bottleneck_norm"]) if "ode_bottleneck_norm" in m else float("nan")

        records.append({
            "run_dir": str(rd),
            "d_model": d_model,
            "weight_decay": wd,
            "seed": seed,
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
            "G_S_geo_train_final": G_S_geo_train_final,
            "G_S_geo_gap_final": G_S_geo_gap_final,
            "ode_bottleneck_cent_final": ode_bottleneck_cent_final,
            "ode_bottleneck_off_final": ode_bottleneck_off_final,
            "ode_bottleneck_norm_final": ode_bottleneck_norm_final,
            "metrics": m,
        })

    # Save summary json
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "metrics"} for r in records], f, indent=2)

    # ---- Phase scatter colored by test error ----
    xs = [r["G_V_cka_mean"] for r in records]
    ys = [r["G_S_train_final"] for r in records]
    test_errors = [1.0 - r["test_acc_final"] for r in records]

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(xs, ys, c=test_errors, cmap="viridis_r", s=60, edgecolors="k", linewidths=0.5)
    plt.colorbar(sc, label="Final test error (1 - acc)")
    plt.xlabel("G_V_cka_mean (gate velocity)")
    plt.ylabel("G_S_train_final (gate stability)")
    plt.title("Phase space scatter (colored by final test error)")
    plt.tight_layout()
    plt.savefig(out_dir / "phase_scatter.png", dpi=200)
    plt.close()

    # ---- Grid of phase trajectories ----
    unique_d_model = sorted(set([r["d_model"] for r in records]))
    unique_wd = sorted(set([r["weight_decay"] for r in records]))

    n_rows = len(unique_wd)
    n_cols = len(unique_d_model)

    fig_w = max(12, 3.5 * n_cols)
    fig_h = max(10, 3.0 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    # Find global axis limits
    global_V_min, global_V_max = np.inf, -np.inf
    global_S_min, global_S_max = np.inf, -np.inf
    for r in records:
        m = r["metrics"]
        V = m.get("G_V_cka", np.array([]))
        S = m.get("G_S_train", np.array([]))
        if V.size == 0 or S.size == 0:
            continue
        mask = np.isfinite(V) & np.isfinite(S)
        Vp, Sp = V[mask], S[mask]
        if Vp.size > 0:
            global_V_min = min(global_V_min, np.min(Vp))
            global_V_max = max(global_V_max, np.max(Vp))
            global_S_min = min(global_S_min, np.min(Sp))
            global_S_max = max(global_S_max, np.max(Sp))
    
    V_margin = (global_V_max - global_V_min) * 0.05 if np.isfinite(global_V_max - global_V_min) else 0.1
    S_margin = (global_S_max - global_S_min) * 0.05 if np.isfinite(global_S_max - global_S_min) else 0.1

    cmap = plt.cm.viridis

    for i_wd, wd in enumerate(unique_wd):
        for j_dm, dm in enumerate(unique_d_model):
            ax = axes[i_wd][j_dm]
            cell = [r for r in records if r["d_model"] == dm and r["weight_decay"] == wd]
            grokked = any(r["test_acc_final"] > 0.9 for r in cell if np.isfinite(r["test_acc_final"]))
            if grokked:
                ax.set_facecolor((0.0, 0.8, 0.0, 0.1))
                for spine in ax.spines.values():
                    spine.set_edgecolor("green")
                    spine.set_linewidth(2.5)
            for r in cell:
                m = r["metrics"]
                V = m.get("G_V_cka", np.array([]))
                S = m.get("G_S_train", np.array([]))
                if V.size == 0 or S.size == 0:
                    continue
                mask = np.isfinite(V) & np.isfinite(S)
                Vp = V[mask]
                Sp = S[mask]
                if Vp.size < 2:
                    continue
                t = np.linspace(0, 1, len(Vp))
                ax.scatter(Vp, Sp, c=t, cmap=cmap, s=20, alpha=0.9, edgecolors="none")
                ax.plot(Vp, Sp, linewidth=1.2, alpha=0.5, color="gray")
            
            if np.isfinite(global_V_min) and np.isfinite(global_V_max):
                ax.set_xlim(global_V_min - V_margin, global_V_max + V_margin)
            if np.isfinite(global_S_min) and np.isfinite(global_S_max):
                ax.set_ylim(global_S_min - S_margin, global_S_max + S_margin)
            if i_wd == 0:
                ax.set_title(f"d_model={dm:g}")
            if j_dm == 0:
                ax.set_ylabel(f"wd={wd:g}\nG_S_train")
            ax.set_xlabel("G_V_cka")
            ax.grid(True, alpha=0.3)

    plt.suptitle("Phase trajectories per grid cell (G_V_cka vs G_S_train over epochs)", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 0.94, 0.95])

    cbar_ax = fig.add_axes([0.95, 0.15, 0.02, 0.7])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Time (early → late)", fontsize=11)

    plt.savefig(out_dir / "phase_grid_trajectories.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ---- Heatmaps for final metrics ----
    def mean_over_seeds(metric_key: str) -> np.ndarray:
        mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
        for i_wd, wd in enumerate(unique_wd):
            for j_dm, dm in enumerate(unique_d_model):
                cell = [r for r in records if r["d_model"] == dm and r["weight_decay"] == wd]
                vals = [r[metric_key] for r in cell if np.isfinite(r[metric_key])]
                if vals:
                    mat[i_wd, j_dm] = float(np.mean(vals))
        return mat

    for metric_key, title, fname in [
        ("G_S_train_final", "Final G_S_train (mean over seeds)", "heatmap_G_S_train_final.png"),
        ("test_acc_final", "Final test accuracy (mean over seeds)", "heatmap_test_acc_final.png"),
        ("G_V_cka_mean", "Mean G_V_cka (mean over seeds)", "heatmap_G_V_cka_mean.png"),
        ("gate_effective_rank_final", "Final gate effective rank (mean over seeds)", "heatmap_gate_effective_rank_final.png"),
        ("path_effective_rank_final", "Final path effective rank (mean over seeds)", "heatmap_path_effective_rank_final.png"),
        ("hidden_effective_rank_final", "Final hidden effective rank (mean over seeds)", "heatmap_hidden_effective_rank_final.png"),
    ]:
        mat = mean_over_seeds(metric_key)
        plt.figure(figsize=(1.8 * n_cols + 2, 1.2 * n_rows + 2))
        plt.imshow(mat, aspect="auto")
        plt.colorbar()
        plt.xticks(range(n_cols), [f"{dm:g}" for dm in unique_d_model], rotation=45)
        plt.yticks(range(n_rows), [f"{wd:g}" for wd in unique_wd])
        plt.xlabel("d_model")
        plt.ylabel("weight_decay")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=220)
        plt.close()

    # ---- ODE summary plots ----
    def moving_average(arr: np.ndarray, window: int) -> np.ndarray:
        if len(arr) < window:
            return arr
        from scipy.ndimage import uniform_filter1d
        return uniform_filter1d(arr.astype(float), size=window, mode='nearest')
    
    def plot_ode_summary(metric_key: str, ylabel: str, title: str, fname: str, log_y: bool = False, log1p: bool = False, smooth_window: int = 0) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        valid_runs = []
        for r in records:
            m = r["metrics"]
            if metric_key not in m:
                continue
            vals = m[metric_key]
            if vals.size == 0 or np.all(np.isnan(vals)):
                continue
            test_err = 1.0 - r["test_acc_final"]
            if not np.isfinite(test_err):
                test_err = 1.0
            valid_runs.append((r, vals, test_err))
        
        if not valid_runs:
            plt.close(fig)
            return
        
        test_errors = [te for _, _, te in valid_runs]
        te_min, te_max = min(test_errors), max(test_errors)
        if te_max - te_min < 1e-12:
            te_max = te_min + 1e-6
        
        cmap = plt.cm.viridis_r
        norm = plt.Normalize(te_min, te_max)
        
        valid_runs.sort(key=lambda x: -x[2])
        
        for r, vals, test_err in valid_runs:
            epochs = r["metrics"].get("epoch", np.arange(len(vals)))
            mask = np.isfinite(vals)
            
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
            
            color = cmap(norm(test_err))
            d_model_val = r["d_model"]
            wd_val = r["weight_decay"]
            ax.plot(plot_epochs, plot_y, color=color, alpha=0.7, linewidth=1.2,
                    label=f"dm={d_model_val:g}, wd={wd_val:g}" if len(valid_runs) <= 10 else None)
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        if log_y or log1p:
            ax.set_yscale("log")
        
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("Final test error (1 - acc)")
        
        if len(valid_runs) <= 10:
            ax.legend(fontsize=8, loc="best")
        
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)
    
    # Plot various ODE metrics
    plot_ode_summary("ode_coherence", "ODE Coherence", 
                     "ODE Coherence over Training (all runs, colored by test error)",
                     "summary_ode_coherence.png")
    
    plot_ode_summary("ode_bottleneck_norm", "ODE Bottleneck (Normalized)",
                     "ODE Normalized Centered Bottleneck over Training (all runs, colored by test error)",
                     "summary_ode_bottleneck_norm.png")
    
    plot_ode_summary("gate_effective_rank", "Gate Effective Rank",
                     "Gate Effective Rank over Training (all runs, colored by test error)",
                     "summary_gate_effective_rank.png")
    
    plot_ode_summary("G_S_train", "Gate Stability (G_S_train)",
                     "Gate Stability over Training (all runs, colored by test error)",
                     "summary_gate_stability.png")
    
    plot_ode_summary("G_V_cka", "Gate Velocity (G_V_cka)",
                     "Gate Kernel Velocity over Training (all runs, colored by test error)",
                     "summary_gate_velocity.png", log_y=True)
    
    plot_ode_summary("test_acc", "Test Accuracy",
                     "Test Accuracy over Training (all runs, colored by test error)",
                     "summary_test_accuracy.png")
    
    # Gate separation metrics (Hamming distances)
    plot_ode_summary("gate_hamming_gap", "Gate Hamming Gap",
                     "Gate Hamming Gap over Training (all runs, colored by test error)",
                     "summary_gate_hamming_gap.png")
    
    plot_ode_summary("gate_nn_acc", "Gate NN Accuracy",
                     "Gate Nearest-Neighbor Accuracy over Training (all runs, colored by test error)",
                     "summary_gate_nn_acc.png")
    
    plot_ode_summary("gate_within_class_hamming", "Gate Within-Class Hamming",
                     "Gate Within-Class Hamming Distance over Training (all runs, colored by test error)",
                     "summary_gate_within_class_hamming.png")
    
    plot_ode_summary("gate_between_class_hamming", "Gate Between-Class Hamming",
                     "Gate Between-Class Hamming Distance over Training (all runs, colored by test error)",
                     "summary_gate_between_class_hamming.png")
    
    print(f"Saved summary to: {out_dir}")


if __name__ == "__main__":
    main()

