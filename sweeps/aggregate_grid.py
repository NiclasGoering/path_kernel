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
        fieldnames = [k for k in (reader.fieldnames or []) if k is not None]
        cols: Dict[str, List[float]] = {k: [] for k in fieldnames}
        for row in reader:
            for k, v in row.items():
                if k is None:
                    continue
                try:
                    cols[k].append(float(v))
                except Exception:
                    cols[k].append(float("nan"))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def safe_nanmean(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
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


def moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """Simple moving average (no SciPy)."""
    arr = np.asarray(arr, dtype=np.float64)
    if window is None or window <= 1 or arr.size < window:
        return arr
    kernel = np.ones(int(window), dtype=np.float64) / float(window)
    return np.convolve(arr, kernel, mode="same")


def align_series(epochs: np.ndarray, vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    epochs = np.asarray(epochs)
    vals = np.asarray(vals)
    n = min(len(epochs), len(vals))
    return epochs[:n], vals[:n]


def first_sustained_crossing(x: np.ndarray, thr: float, patience: int = 3) -> Optional[int]:
    """
    Return the first index i such that x[i:i+patience] are all >= thr (and finite).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return None
    ok = np.isfinite(x) & (x >= thr)
    if patience <= 1:
        idxs = np.where(ok)[0]
        return int(idxs[0]) if idxs.size else None
    for i in range(0, len(ok) - patience + 1):
        if np.all(ok[i:i + patience]):
            return i
    return None


def str_to_bool(v: str) -> bool:
    """Convert string to boolean for argparse."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f'Boolean value expected, got: {v}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=str, required=True, help="Directory containing run subfolders (e.g. runs/modadd_mlp_sweep).")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for summary plots.")
    ap.add_argument("--alpha_key", type=str, default="model.alpha", help="Config key for alpha.")
    ap.add_argument("--wd_key", type=str, default="training.weight_decay", help="Config key for weight_decay.")
    ap.add_argument("--predict", type=str_to_bool, default=True, help="Whether to run plateau classifier and hazard time prediction (true/false).")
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

        alpha = float(get_cfg(cfg, args.alpha_key) or cfg.get("model", {}).get("alpha", float("nan")))
        wd = float(get_cfg(cfg, args.wd_key) or cfg.get("training", {}).get("weight_decay", float("nan")))
        seed = int(cfg.get("seed", -1))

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

        # Effective ranks (more informative than raw ranks)
        gate_effective_rank_final = last_finite(m["gate_effective_rank"]) if "gate_effective_rank" in m else float("nan")
        path_effective_rank_final = last_finite(m["path_effective_rank"]) if "path_effective_rank" in m else float("nan")
        hidden_effective_rank_final = last_finite(m["hidden_effective_rank"]) if "hidden_effective_rank" in m else float("nan")

        # New geometric stability metrics
        G_S_geo_train_final = last_finite(m["G_S_geo_train"]) if "G_S_geo_train" in m else float("nan")
        G_S_geo_gap_final = last_finite(m["G_S_geo_gap"]) if "G_S_geo_gap" in m else float("nan")
        G_S_geo_gap_train_final = last_finite(m["G_S_geo_gap_train"]) if "G_S_geo_gap_train" in m else float("nan")

        # New bottleneck metrics
        ode_bottleneck_cent_final = last_finite(m["ode_bottleneck_cent"]) if "ode_bottleneck_cent" in m else float("nan")
        ode_bottleneck_off_final = last_finite(m["ode_bottleneck_off"]) if "ode_bottleneck_off" in m else float("nan")
        ode_bottleneck_norm_final = last_finite(m["ode_bottleneck_norm"]) if "ode_bottleneck_norm" in m else float("nan")

        # Memorization metrics
        mem_lev_gate_mean_final = last_finite(m["mem_lev_gate_mean"]) if "mem_lev_gate_mean" in m else float("nan")
        mem_lev_gate_frac_0_9_final = last_finite(m["mem_lev_gate_frac_0.9"]) if "mem_lev_gate_frac_0.9" in m else float("nan")
        mem_d_eff_gate_final = last_finite(m["mem_d_eff_gate"]) if "mem_d_eff_gate" in m else float("nan")
        dirichlet_gate_E_final = last_finite(m["dirichlet_gate_E"]) if "dirichlet_gate_E" in m else float("nan")
        dirichlet_gate_E_norm_final = last_finite(m["dirichlet_gate_E_norm"]) if "dirichlet_gate_E_norm" in m else float("nan")

        mem_lev_path_mean_final = last_finite(m["mem_lev_path_mean"]) if "mem_lev_path_mean" in m else float("nan")
        mem_lev_path_frac_0_9_final = last_finite(m["mem_lev_path_frac_0.9"]) if "mem_lev_path_frac_0.9" in m else float("nan")
        mem_d_eff_path_final = last_finite(m["mem_d_eff_path"]) if "mem_d_eff_path" in m else float("nan")
        dirichlet_path_E_final = last_finite(m["dirichlet_path_E"]) if "dirichlet_path_E" in m else float("nan")
        dirichlet_path_E_norm_final = last_finite(m["dirichlet_path_E_norm"]) if "dirichlet_path_E_norm" in m else float("nan")

        # Circulant gate kernel metrics
        gate_circulant_error_final = last_finite(m["gate_circulant_error"]) if "gate_circulant_error" in m else float("nan")
        gate_toeplitz_error_final = last_finite(m["gate_toeplitz_error"]) if "gate_toeplitz_error" in m else float("nan")
        gate_sum_effective_rank_final = last_finite(m["gate_sum_effective_rank"]) if "gate_sum_effective_rank" in m else float("nan")

        records.append({
            "run_dir": str(rd),
            "alpha": alpha,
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
            "G_S_geo_gap_train_final": G_S_geo_gap_train_final,
            "ode_bottleneck_cent_final": ode_bottleneck_cent_final,
            "ode_bottleneck_off_final": ode_bottleneck_off_final,
            "ode_bottleneck_norm_final": ode_bottleneck_norm_final,
            "mem_lev_gate_mean_final": mem_lev_gate_mean_final,
            "mem_lev_gate_frac_0.9_final": mem_lev_gate_frac_0_9_final,
            "mem_d_eff_gate_final": mem_d_eff_gate_final,
            "dirichlet_gate_E_final": dirichlet_gate_E_final,
            "dirichlet_gate_E_norm_final": dirichlet_gate_E_norm_final,
            "mem_lev_path_mean_final": mem_lev_path_mean_final,
            "mem_lev_path_frac_0.9_final": mem_lev_path_frac_0_9_final,
            "mem_d_eff_path_final": mem_d_eff_path_final,
            "dirichlet_path_E_final": dirichlet_path_E_final,
            "dirichlet_path_E_norm_final": dirichlet_path_E_norm_final,
            "gate_circulant_error_final": gate_circulant_error_final,
            "gate_toeplitz_error_final": gate_toeplitz_error_final,
            "gate_sum_effective_rank_final": gate_sum_effective_rank_final,
            "metrics": m,
        })

    # Save summary json
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "metrics"} for r in records], f, indent=2)

    # ---- Phase scatter colored by final test error (1 - test_acc) ----
    alphas = [r["alpha"] for r in records]
    wds = [r["weight_decay"] for r in records]
    wds_log = [math.log10(max(1e-12, wd)) for wd in wds]  # for smoother coloring if needed

    _ = _norm01(alphas)
    _ = _norm01(wds_log)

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
    plt.savefig(out_dir / "phase_scatter_rgb.png", dpi=200)
    plt.close()

    # ---- Grid of phase trajectories (rows=weight_decay, cols=alpha) ----
    unique_alpha = sorted(set(a for a in alphas if np.isfinite(a)))
    unique_wd = sorted(set(w for w in wds if np.isfinite(w)))

    n_rows = len(unique_wd)
    n_cols = len(unique_alpha)

    if n_rows == 0 or n_cols == 0:
        print("No finite alpha/wd found; skipping grid plots.")
    else:
        fig_w = max(12, 3.5 * n_cols)
        fig_h = max(10, 3.0 * n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

        # First pass: find global axis limits (using gate metrics)
        global_V_min, global_V_max = np.inf, -np.inf
        global_S_min, global_S_max = np.inf, -np.inf
        for r in records:
            m = r["metrics"]
            V = m.get("G_V_cka", np.array([]))
            S = m.get("G_S_train", np.array([]))
            n = min(len(V), len(S))
            V, S = V[:n], S[:n]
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
            for j_a, a in enumerate(unique_alpha):
                ax = axes[i_wd][j_a]
                cell = [r for r in records if r["alpha"] == a and r["weight_decay"] == wd]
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
                    n = min(len(V), len(S))
                    V, S = V[:n], S[:n]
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
                    ax.set_title(f"alpha={a:g}")
                if j_a == 0:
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

        # ---- Grid of phase trajectories: gate_effective_rank vs G_S_train ----
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

        global_R_min, global_R_max = np.inf, -np.inf
        global_S2_min, global_S2_max = np.inf, -np.inf
        for r in records:
            m = r["metrics"]
            R = m.get("gate_effective_rank", np.array([]))
            S = m.get("G_S_train", np.array([]))
            n = min(len(R), len(S))
            R, S = R[:n], S[:n]
            if R.size == 0 or S.size == 0:
                continue
            mask = np.isfinite(R) & np.isfinite(S)
            Rp, Sp = R[mask], S[mask]
            if Rp.size > 0:
                global_R_min = min(global_R_min, np.min(Rp))
                global_R_max = max(global_R_max, np.max(Rp))
                global_S2_min = min(global_S2_min, np.min(Sp))
                global_S2_max = max(global_S2_max, np.max(Sp))

        R_margin = (global_R_max - global_R_min) * 0.05 if np.isfinite(global_R_max - global_R_min) else 0.1
        S2_margin = (global_S2_max - global_S2_min) * 0.05 if np.isfinite(global_S2_max - global_S2_min) else 0.1

        cmap = plt.cm.viridis

        for i_wd, wd in enumerate(unique_wd):
            for j_a, a in enumerate(unique_alpha):
                ax = axes[i_wd][j_a]
                cell = [r for r in records if r["alpha"] == a and r["weight_decay"] == wd]
                grokked = any(r["test_acc_final"] > 0.9 for r in cell if np.isfinite(r["test_acc_final"]))
                if grokked:
                    ax.set_facecolor((0.0, 0.8, 0.0, 0.1))
                    for spine in ax.spines.values():
                        spine.set_edgecolor("green")
                        spine.set_linewidth(2.5)

                for r in cell:
                    m = r["metrics"]
                    R = m.get("gate_effective_rank", np.array([]))
                    S = m.get("G_S_train", np.array([]))
                    test_acc = m.get("test_acc", np.array([]))
                    test_loss = m.get("test_loss", np.array([]))
                    n = min(len(R), len(S), len(test_acc) if test_acc.size else 10**12, len(test_loss) if test_loss.size else 10**12)
                    n = int(n if np.isfinite(n) else min(len(R), len(S)))
                    R, S = R[:n], S[:n]
                    if test_acc.size:
                        test_acc = test_acc[:n]
                    if test_loss.size:
                        test_loss = test_loss[:n]

                    if R.size == 0 or S.size == 0:
                        continue
                    mask = np.isfinite(R) & np.isfinite(S)
                    Rp = R[mask]
                    Sp = S[mask]
                    if Rp.size < 2:
                        continue

                    if test_acc.size:
                        tv = test_acc[mask]
                        if np.any(np.isfinite(tv)):
                            lo, hi = np.nanmin(tv), np.nanmax(tv)
                            t = (tv - lo) / (hi - lo) if hi > lo else np.zeros_like(tv)
                        else:
                            t = np.zeros_like(tv)
                    elif test_loss.size:
                        tv = test_loss[mask]
                        if np.any(np.isfinite(tv)):
                            lo, hi = np.nanmin(tv), np.nanmax(tv)
                            t = 1.0 - (tv - lo) / (hi - lo) if hi > lo else np.ones_like(tv)
                        else:
                            t = np.ones_like(tv)
                    else:
                        t = np.linspace(0, 1, len(Rp))

                    ax.scatter(Rp, Sp, c=t, cmap=cmap, s=20, alpha=0.9, edgecolors="none")
                    ax.plot(Rp, Sp, linewidth=1.2, alpha=0.5, color="gray")

                if np.isfinite(global_R_min) and np.isfinite(global_R_max):
                    ax.set_xlim(global_R_min - R_margin, global_R_max + R_margin)
                if np.isfinite(global_S2_min) and np.isfinite(global_S2_max):
                    ax.set_ylim(global_S2_min - S2_margin, global_S2_max + S2_margin)
                if i_wd == 0:
                    ax.set_title(f"alpha={a:g}")
                if j_a == 0:
                    ax.set_ylabel(f"wd={wd:g}\nG_S_train")
                ax.set_xlabel("gate_effective_rank")
                ax.grid(True, alpha=0.3)

        plt.suptitle("Phase trajectories per grid cell (gate_effective_rank vs G_S_train over epochs)", fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 0.94, 0.95])

        cbar_ax = fig.add_axes([0.95, 0.15, 0.02, 0.7])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Test Error (Blue=High, Green=Low)", fontsize=11)

        plt.savefig(out_dir / "phase_grid_rank_vs_stability.png", dpi=220, bbox_inches="tight")
        plt.close()

    # ---- Heatmaps for final metrics ----
    def mean_over_seeds(metric_key: str) -> np.ndarray:
        mat = np.full((len(unique_wd), len(unique_alpha)), np.nan, dtype=np.float64)
        for i_wd, wd in enumerate(unique_wd):
            for j_a, a in enumerate(unique_alpha):
                cell = [r for r in records if r["alpha"] == a and r["weight_decay"] == wd]
                vals = [r[metric_key] for r in cell if metric_key in r and np.isfinite(r[metric_key])]
                if vals:
                    mat[i_wd, j_a] = float(np.mean(vals))
        return mat

    HEATMAP_SPECS = [
        ("G_S_train_final", "Final G_S_train (mean over seeds)", "heatmap_G_S_train_final.png"),
        ("test_acc_final", "Final test accuracy (mean over seeds)", "heatmap_test_acc_final.png"),
        ("G_V_cka_mean", "Mean G_V_cka (mean over seeds)", "heatmap_G_V_cka_mean.png"),
        ("gate_rank_final", "Final gate rank (mean over seeds)", "heatmap_gate_rank_final.png"),
        ("gate_effective_rank_final", "Final gate effective rank (mean over seeds)", "heatmap_gate_effective_rank_final.png"),
        ("S_train_final", "Final S_train (mean over seeds)", "heatmap_S_train_final.png"),
        ("V_cka_mean", "Mean V_cka (mean over seeds)", "heatmap_V_cka_mean.png"),
        ("path_rank_final", "Final path rank (mean over seeds)", "heatmap_path_rank_final.png"),
        ("path_effective_rank_final", "Final path effective rank (mean over seeds)", "heatmap_path_effective_rank_final.png"),
        ("hidden_effective_rank_final", "Final hidden effective rank (mean over seeds)", "heatmap_hidden_effective_rank_final.png"),
        ("mem_lev_gate_mean_final", "Final Leverage Mean (Gate) (mean over seeds)", "heatmap_mem_lev_gate_mean_final.png"),
        ("mem_lev_gate_frac_0.9_final", "Final High Leverage Fraction (Gate) (mean over seeds)", "heatmap_mem_lev_gate_frac_0.9_final.png"),
        ("mem_d_eff_gate_final", "Final Effective Dimension (Gate) (mean over seeds)", "heatmap_mem_d_eff_gate_final.png"),
        ("dirichlet_gate_E_norm_final", "Final Normalized Dirichlet Energy (Gate) (mean over seeds)", "heatmap_dirichlet_gate_E_norm_final.png"),
        ("mem_lev_path_mean_final", "Final Leverage Mean (Path) (mean over seeds)", "heatmap_mem_lev_path_mean_final.png"),
        ("mem_lev_path_frac_0.9_final", "Final High Leverage Fraction (Path) (mean over seeds)", "heatmap_mem_lev_path_frac_0.9_final.png"),
        ("mem_d_eff_path_final", "Final Effective Dimension (Path) (mean over seeds)", "heatmap_mem_d_eff_path_final.png"),
        ("dirichlet_path_E_norm_final", "Final Normalized Dirichlet Energy (Path) (mean over seeds)", "heatmap_dirichlet_path_E_norm_final.png"),
    ]

    if unique_alpha and unique_wd:
        for metric_key, title, fname in HEATMAP_SPECS:
            mat = mean_over_seeds(metric_key)
            plt.figure(figsize=(1.8 * len(unique_alpha) + 2, 1.2 * len(unique_wd) + 2))
            plt.imshow(mat, aspect="auto")
            plt.colorbar()
            plt.xticks(range(len(unique_alpha)), [f"{a:g}" for a in unique_alpha], rotation=45)
            plt.yticks(range(len(unique_wd)), [f"{wd:g}" for wd in unique_wd])
            plt.xlabel("alpha")
            plt.ylabel("weight_decay")
            plt.title(title)
            plt.tight_layout()
            plt.savefig(out_dir / fname, dpi=220)
            plt.close()

    # ---- ODE summary plots: all runs overlaid, colored by final test error ----
    def plot_ode_summary(
        metric_key: str,
        ylabel: str,
        title: str,
        fname: str,
        log_y: bool = False,
        log1p: bool = False,
        smooth_window: int = 0
    ) -> None:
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

        test_errors2 = [te for _, _, te in valid_runs]
        te_min, te_max = min(test_errors2), max(test_errors2)
        if te_max - te_min < 1e-12:
            te_max = te_min + 1e-6

        cmap = plt.cm.viridis_r
        norm = plt.Normalize(te_min, te_max)

        # draw worst first so best is on top
        valid_runs.sort(key=lambda x: -x[2])

        for r, vals, test_err in valid_runs:
            epochs = r["metrics"].get("epoch", np.arange(len(vals)))
            epochs, vals = align_series(epochs, vals)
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
            if smooth_window and smooth_window > 1 and len(plot_y) >= smooth_window:
                plot_y = moving_average(plot_y, smooth_window)

            color = cmap(norm(test_err))
            ax.plot(plot_epochs, plot_y, color=color, alpha=0.7, linewidth=1.2)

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

        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)

    # All the plot_ode_summary calls you had (kept via a list to avoid 500+ repeated lines)
    ODE_SUMMARY_SPECS = [
        ("ode_coherence", "ODE Coherence", "ODE Coherence over Training (all runs, colored by test error)", "summary_ode_coherence.png", False, False, 0),
        ("ode_remainder", "ODE Remainder (1 + value)", "ODE Remainder over Training (smoothed over 200 epochs, colored by test error)", "summary_ode_remainder.png", False, True, 200),
        ("ode_bottleneck", "ODE Bottleneck", "ODE Bottleneck over Training (all runs, colored by test error)", "summary_ode_bottleneck.png", False, False, 0),
        ("ode_bottleneck_cent", "ODE Bottleneck (Centered)", "ODE Centered Context Bottleneck (β_cent) over Training (all runs, colored by test error)", "summary_ode_bottleneck_cent.png", False, False, 0),
        ("ode_bottleneck_off", "ODE Bottleneck (Off-Diagonal)", "ODE Off-Diagonal Bottleneck (β_off) over Training (all runs, colored by test error)", "summary_ode_bottleneck_off.png", False, False, 0),
        ("ode_bottleneck_norm", "ODE Bottleneck (Normalized)", "ODE Normalized Centered Bottleneck (β_norm) over Training (all runs, colored by test error)", "summary_ode_bottleneck_norm.png", False, False, 0),
        ("ode_mobility_mean", "ODE Mobility (mean)", "ODE Mean Mobility over Training (all runs, colored by test error)", "summary_ode_mobility_mean.png", True, False, 0),
        ("ode_coherence_corr", "ODE Coherence Correlation (γ_corr)", "ODE Coherence Correlation over Training (all runs, colored by test error)", "summary_ode_coherence_corr.png", False, False, 0),
        ("ode_delta_norm", "ODE Delta Norm ||ΔK^G||_F", "ODE Delta Norm over Training (all runs, colored by test error)", "summary_ode_delta_norm.png", True, False, 0),
        ("ode_second_order_frac", "ODE Second-Order Fraction", "ODE Second-Order Fraction over Training (all runs, colored by test error)", "summary_ode_second_order_frac.png", False, False, 0),

        ("G_S_train", "Gate Stability (G_S_train)", "Gate Stability over Training (all runs, colored by test error)", "summary_gate_stability.png", False, False, 0),

        ("G_S_geo_train", "Gate Stability Geo (G_S_geo_train)", "Gate Stability (geometric mean, train) over Training (all runs, colored by test error)", "summary_gate_stability_geo_train.png", False, False, 0),
        ("G_S_geo_test", "Gate Stability Geo (G_S_geo_test)", "Gate Stability (geometric mean, test) over Training (all runs, colored by test error)", "summary_gate_stability_geo_test.png", False, False, 0),
        ("G_S_geo_gap", "Gate Stability Geo Gap", "Gate Stability Geo Gap (train - test) over Training (all runs, colored by test error)", "summary_gate_stability_geo_gap.png", False, False, 0),

        ("G_S_geo_pos_train", "Gate Stability Geo Pos (train)", "Gate Stability Geo Positive Pairs (train) over Training (all runs, colored by test error)", "summary_gate_stability_geo_pos_train.png", False, False, 0),
        ("G_S_geo_neg_train", "Gate Stability Geo Neg (train)", "Gate Stability Geo Negative Pairs (train) over Training (all runs, colored by test error)", "summary_gate_stability_geo_neg_train.png", False, False, 0),
        ("G_S_geo_gap_train", "Gate Stability Geo Gap (train)", "Gate Stability Geo Gap: Pos - Neg (train) over Training (all runs, colored by test error)", "summary_gate_stability_geo_gap_train.png", False, False, 0),

        ("G_S_geo_pos_test", "Gate Stability Geo Pos (test)", "Gate Stability Geo Positive Pairs (test) over Training (all runs, colored by test error)", "summary_gate_stability_geo_pos_test.png", False, False, 0),
        ("G_S_geo_neg_test", "Gate Stability Geo Neg (test)", "Gate Stability Geo Negative Pairs (test) over Training (all runs, colored by test error)", "summary_gate_stability_geo_neg_test.png", False, False, 0),
        ("G_S_geo_gap_test", "Gate Stability Geo Gap (test)", "Gate Stability Geo Gap: Pos - Neg (test) over Training (all runs, colored by test error)", "summary_gate_stability_geo_gap_test.png", False, False, 0),

        ("gate_effective_rank", "Gate Effective Rank", "Gate Effective Rank over Training (all runs, colored by test error)", "summary_gate_effective_rank.png", False, False, 0),
        ("gate_effective_rank", "Gate Effective Rank", "Gate Effective Rank over Training (all runs, colored by test error, log scale)", "summary_gate_effective_rank_log.png", True, False, 0),

        ("shap_gate_share", "Shapley Gate Share", "Shapley Gate Share over Training (all runs, colored by test error)", "summary_shap_gate_share.png", False, False, 0),
        ("shap_gate_share_abs", "Shapley Gate Share (abs)", "Shapley Gate Share (absolute) over Training (all runs, colored by test error)", "summary_shap_gate_share_abs.png", False, False, 0),
        ("shap_gate_share_abs", "Shapley Gate Share (abs)", "Shapley Gate Share (absolute) over Training (smoothed over 100 epochs, colored by test error)", "summary_shap_gate_share_abs_smoothed.png", False, False, 100),
        ("shap_synergy", "Shapley Synergy", "Shapley Synergy over Training (all runs, colored by test error)", "summary_shap_synergy.png", False, False, 0),

        ("ode_bottleneck_norm_0", "ODE Bottleneck Norm Layer 0", "ODE Normalized Bottleneck Layer 0 (β_norm_0) over Training (all runs, colored by test error)", "summary_ode_bottleneck_norm_layer0.png", False, False, 0),
        ("ode_bottleneck_norm_5", "ODE Bottleneck Norm Layer 5", "ODE Normalized Bottleneck Layer 5 (β_norm_5) over Training (all runs, colored by test error)", "summary_ode_bottleneck_norm_layer5.png", False, False, 0),

        ("ode_context_energy_0", "ODE Context Energy Layer 0", "ODE Context Energy Layer 0 (E_0) over Training (all runs, colored by test error)", "summary_ode_context_energy_layer0.png", False, False, 0),
        ("ode_context_concentration_0", "ODE Context Concentration Layer 0", "ODE Context Concentration Layer 0 (Q_0) over Training (all runs, colored by test error)", "summary_ode_context_concentration_layer0.png", False, False, 0),

        ("ode_context_norm_cent_0", "ODE Centered Context Norm Layer 0", "ODE Centered Context Norm Layer 0 over Training (all runs, colored by test error)", "summary_ode_context_norm_cent_layer0.png", False, False, 0),
        ("ode_context_norm_off_0", "ODE Off-Diagonal Context Norm Layer 0", "ODE Off-Diagonal Context Norm Layer 0 over Training (all runs, colored by test error)", "summary_ode_context_norm_off_layer0.png", False, False, 0),
        ("ode_context_norm_cent_5", "ODE Centered Context Norm Layer 5", "ODE Centered Context Norm Layer 5 over Training (all runs, colored by test error)", "summary_ode_context_norm_cent_layer5.png", False, False, 0),
        ("ode_context_norm_off_5", "ODE Off-Diagonal Context Norm Layer 5", "ODE Off-Diagonal Context Norm Layer 5 over Training (all runs, colored by test error)", "summary_ode_context_norm_off_layer5.png", False, False, 0),

        ("hidden_effective_rank", "Hidden Effective Rank", "Hidden Effective Rank over Training (all runs, colored by test error)", "summary_hidden_effective_rank.png", True, False, 0),

        ("H_V_cka", "Hidden Velocity (H_V_cka)", "Hidden Kernel Velocity over Training (all runs, colored by test error)", "summary_hidden_velocity.png", True, False, 0),
        ("G_V_cka", "Gate Velocity (G_V_cka)", "Gate Kernel Velocity over Training (all runs, colored by test error)", "summary_gate_velocity.png", True, False, 0),
        ("V_cka", "Path Kernel Velocity (V_cka)", "Path Kernel Velocity over Training (all runs, colored by test error)", "summary_path_velocity.png", True, False, 0),

        ("gate_readout_acc", "Gate Readout Accuracy", "Gate Readout Accuracy over Training (all runs, colored by test error)", "summary_gate_readout_acc.png", False, False, 0),
        ("gate_readout_train_acc", "Gate Readout Train Accuracy", "Gate Readout Train Accuracy over Training (all runs, colored by test error)", "summary_gate_readout_train_acc.png", False, False, 0),
        ("gate_probe_frac_active", "Gate Probe Fraction Active", "Gate Probe Fraction Active over Training (all runs, colored by test error)", "summary_gate_probe_frac_active.png", False, False, 0),

        ("gate_hamming_gap", "Gate Hamming Gap", "Gate Hamming Gap over Training (all runs, colored by test error)", "summary_gate_hamming_gap.png", False, False, 0),
        ("gate_nn_acc", "Gate NN Accuracy", "Gate Nearest-Neighbor Accuracy over Training (all runs, colored by test error)", "summary_gate_nn_acc.png", False, False, 0),
        ("gate_within_class_hamming", "Gate Within-Class Hamming", "Gate Within-Class Hamming Distance over Training (all runs, colored by test error)", "summary_gate_within_class_hamming.png", False, False, 0),
        ("gate_between_class_hamming", "Gate Between-Class Hamming", "Gate Between-Class Hamming Distance over Training (all runs, colored by test error)", "summary_gate_between_class_hamming.png", False, False, 0),

        ("gate_flips_total", "Total Gate Flips", "Total Gate Flips over Training (all runs, colored by test error)", "summary_gate_flips_total.png", False, False, 0),
        ("gate_flips_per_sample", "Gate Flips per Sample", "Gate Flips per Sample over Training (all runs, colored by test error)", "summary_gate_flips_per_sample.png", False, False, 0),
        ("gate_flip_rate", "Gate Flip Rate", "Gate Flip Rate over Training (all runs, colored by test error)", "summary_gate_flip_rate.png", False, False, 0),

        ("G_KTA_train", "Gate KTA (train)", "Gate KTA Train over Training (all runs, colored by test error)", "summary_gate_kta_train.png", False, False, 0),
        ("G_KTA_test", "Gate KTA (test)", "Gate KTA Test over Training (all runs, colored by test error)", "summary_gate_kta_test.png", False, False, 0),
        ("H_KTA_train", "Hidden KTA (train)", "Hidden KTA Train over Training (all runs, colored by test error)", "summary_hidden_kta_train.png", False, False, 0),
        ("H_KTA_test", "Hidden KTA (test)", "Hidden KTA Test over Training (all runs, colored by test error)", "summary_hidden_kta_test.png", False, False, 0),

        ("tau", "τ (Grokking Score)", "Grokking Score (τ) over Training (all runs, colored by test error)", "summary_tau.png", False, False, 0),
        ("tau_signed", "τ Signed", "Signed Grokking Score over Training (all runs, colored by test error)", "summary_tau_signed.png", False, False, 0),
        ("tau_abs", "τ Absolute", "Absolute Grokking Score over Training (all runs, colored by test error)", "summary_tau_abs.png", False, False, 0),

        ("mem_lev_gate_mean", "Leverage Mean (Gate)", "Leverage Score Mean (Gate Kernel) over Training (all runs, colored by test error)", "summary_mem_lev_gate_mean.png", False, False, 0),
        ("mem_lev_gate_frac_0.9", "Fraction Leverage > 0.9 (Gate)", "Fraction of High Leverage Points (Gate Kernel) over Training (all runs, colored by test error)", "summary_mem_lev_gate_frac_0.9.png", False, False, 0),
        ("mem_lev_path_mean", "Leverage Mean (Path)", "Leverage Score Mean (Path Kernel) over Training (all runs, colored by test error)", "summary_mem_lev_path_mean.png", False, False, 0),
        ("mem_lev_path_frac_0.9", "Fraction Leverage > 0.9 (Path)", "Fraction of High Leverage Points (Path Kernel) over Training (all runs, colored by test error)", "summary_mem_lev_path_frac_0.9.png", False, False, 0),

        ("mem_d_eff_gate", "Effective Dimension (Gate)", "Effective Dimension (Gate Kernel) over Training (all runs, colored by test error)", "summary_mem_d_eff_gate.png", False, False, 0),
        ("mem_d_eff_path", "Effective Dimension (Path)", "Effective Dimension (Path Kernel) over Training (all runs, colored by test error)", "summary_mem_d_eff_path.png", False, False, 0),

        ("dirichlet_gate_E", "Dirichlet Energy (Gate)", "Dirichlet Energy (Gate Kernel) over Training (all runs, colored by test error)", "summary_dirichlet_gate_E.png", False, False, 0),
        ("dirichlet_gate_E_norm", "Normalized Dirichlet Energy (Gate)", "Normalized Dirichlet Energy (Gate Kernel) over Training (all runs, colored by test error)", "summary_dirichlet_gate_E_norm.png", False, False, 0),
        ("dirichlet_path_E", "Dirichlet Energy (Path)", "Dirichlet Energy (Path Kernel) over Training (all runs, colored by test error)", "summary_dirichlet_path_E.png", False, False, 0),
        ("dirichlet_path_E_norm", "Normalized Dirichlet Energy (Path)", "Normalized Dirichlet Energy (Path Kernel) over Training (all runs, colored by test error)", "summary_dirichlet_path_E_norm.png", False, False, 0),
    ]

    for key, ylabel, title, fname, log_y, log1p, smooth in ODE_SUMMARY_SPECS:
        plot_ode_summary(key, ylabel, title, fname, log_y=log_y, log1p=log1p, smooth_window=smooth)

    # ---- Topological Reynolds Number: Re_topo = (Coherence / Chaos) × Mobility ----
    def plot_reynolds_number(smooth_window: int = 10) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))

        valid_runs = []
        for r in records:
            m = r["metrics"]
            if "ode_coherence" not in m or "ode_remainder" not in m or "ode_mobility_mean" not in m:
                continue
            coherence = m["ode_coherence"]
            chaos = m["ode_remainder"]
            mobility = m["ode_mobility_mean"]
            n = min(len(coherence), len(chaos), len(mobility))
            coherence, chaos, mobility = coherence[:n], chaos[:n], mobility[:n]
            if coherence.size == 0:
                continue
            eps = 1e-12
            re_topo = (coherence / (np.abs(chaos) + eps)) * mobility
            if np.all(np.isnan(re_topo)):
                continue
            test_err = 1.0 - r["test_acc_final"]
            if not np.isfinite(test_err):
                test_err = 1.0
            valid_runs.append((r, re_topo, test_err))

        if not valid_runs:
            plt.close(fig)
            return

        test_errors3 = [te for _, _, te in valid_runs]
        te_min, te_max = min(test_errors3), max(test_errors3)
        if te_max - te_min < 1e-12:
            te_max = te_min + 1e-6

        cmap = plt.cm.viridis_r
        norm = plt.Normalize(te_min, te_max)

        valid_runs.sort(key=lambda x: -x[2])

        for r, re_topo, test_err in valid_runs:
            epochs = r["metrics"].get("epoch", np.arange(len(re_topo)))
            epochs, re_topo = align_series(epochs, re_topo)
            mask = np.isfinite(re_topo) & (re_topo > 0)
            if np.sum(mask) < 2:
                continue
            plot_epochs = epochs[mask]
            plot_y = re_topo[mask]
            if smooth_window > 1 and len(plot_y) >= smooth_window:
                plot_y = moving_average(plot_y, smooth_window)
            ax.plot(plot_epochs, plot_y, color=cmap(norm(test_err)), alpha=0.7, linewidth=1.2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$Re_{topo} = \frac{\gamma}{\rho} \times \mu$")
        ax.set_title(r"Topological Reynolds Number: $Re_{topo} = \frac{Coherence}{Chaos} \times Mobility$")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("Final test error (1 - acc)")

        fig.tight_layout()
        fig.savefig(out_dir / "summary_reynolds_number.png", dpi=200)
        plt.close(fig)

    plot_reynolds_number(smooth_window=10)

    # ---- Circuit Lambda ----
    def plot_circuit_lambda(smooth_window: int = 10) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))

        valid_runs = []
        for r in records:
            m = r["metrics"]
            if "ho_rho_1" not in m or "ho_rho_2" not in m or "ho_rho_higher" not in m or "ode_mobility_mean" not in m:
                continue
            rho_1 = m["ho_rho_1"]
            rho_2 = m["ho_rho_2"]
            rho_higher = m["ho_rho_higher"]
            mobility = m["ode_mobility_mean"]
            n = min(len(rho_1), len(rho_2), len(rho_higher), len(mobility))
            rho_1, rho_2, rho_higher, mobility = rho_1[:n], rho_2[:n], rho_higher[:n], mobility[:n]
            if n < 2:
                continue

            eps = 1e-12
            signal = rho_1 + rho_2
            noise = rho_higher + eps
            lambda_t = (signal / noise) * np.tanh(mobility)

            if np.all(np.isnan(lambda_t)):
                continue

            test_err = 1.0 - r["test_acc_final"]
            if not np.isfinite(test_err):
                test_err = 1.0
            valid_runs.append((r, lambda_t, test_err))

        if not valid_runs:
            plt.close(fig)
            return

        test_errors4 = [te for _, _, te in valid_runs]
        te_min, te_max = min(test_errors4), max(test_errors4)
        if te_max - te_min < 1e-12:
            te_max = te_min + 1e-6

        cmap = plt.cm.viridis_r
        norm = plt.Normalize(te_min, te_max)

        valid_runs.sort(key=lambda x: -x[2])

        for r, lambda_t, test_err in valid_runs:
            epochs = r["metrics"].get("epoch", np.arange(len(lambda_t)))
            epochs, lambda_t = align_series(epochs, lambda_t)
            mask = np.isfinite(lambda_t) & (lambda_t > 0)
            if np.sum(mask) < 2:
                continue
            plot_epochs = epochs[mask]
            plot_y = lambda_t[mask]
            if smooth_window > 1 and len(plot_y) >= smooth_window:
                plot_y = moving_average(plot_y, smooth_window)
            ax.plot(plot_epochs, plot_y, color=cmap(norm(test_err)), alpha=0.7, linewidth=1.2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\Lambda = \frac{\rho_1 + \rho_2}{\rho_{higher} + \epsilon} \times \tanh(\mu)$")
        ax.set_title(r"Circuit Lambda: $\Lambda = \frac{\rho_1 + \rho_2}{\rho_{higher} + \epsilon} \times \tanh(\mu)$" +
                     "\n(Signal: Linear + Pairwise, Noise: Higher Order)")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("Final test error (1 - acc)")

        fig.tight_layout()
        fig.savefig(out_dir / "summary_circuit_lambda.png", dpi=200)
        plt.close(fig)

    plot_circuit_lambda(smooth_window=10)

    # ---- Grid of E_min vs r_PR_min_norm trajectory plots (rows=alpha, cols=weight_decay) ----
    def plot_E_min_vs_r_PR_min_norm_grid() -> None:
        n_rows2 = len(unique_alpha)
        n_cols2 = len(unique_wd)
        if n_rows2 == 0 or n_cols2 == 0:
            return

        fig_w2 = max(12, 3.5 * n_cols2)
        fig_h2 = max(10, 3.0 * n_rows2)
        fig, axes = plt.subplots(n_rows2, n_cols2, figsize=(fig_w2, fig_h2), squeeze=False)

        global_E_min, global_E_max = np.inf, -np.inf
        global_r_min, global_r_max = np.inf, -np.inf
        for r in records:
            m = r["metrics"]
            E = m.get("ode_E_min", np.array([]))
            r_PR = m.get("ode_r_PR_min_norm", np.array([]))
            n = min(len(E), len(r_PR))
            E, r_PR = E[:n], r_PR[:n]
            if n < 2:
                continue
            mask = np.isfinite(E) & np.isfinite(r_PR)
            Ep, rp = E[mask], r_PR[mask]
            if Ep.size > 0:
                global_E_min = min(global_E_min, np.min(Ep))
                global_E_max = max(global_E_max, np.max(Ep))
                global_r_min = min(global_r_min, np.min(rp))
                global_r_max = max(global_r_max, np.max(rp))

        E_margin = (global_E_max - global_E_min) * 0.05 if np.isfinite(global_E_max - global_E_min) else 0.1
        r_margin = (global_r_max - global_r_min) * 0.05 if np.isfinite(global_r_max - global_r_min) else 0.1

        cmap = plt.cm.viridis

        for i_alpha, alpha in enumerate(unique_alpha):
            for j_wd, wd in enumerate(unique_wd):
                ax = axes[i_alpha][j_wd]
                cell = [r for r in records if r["alpha"] == alpha and r["weight_decay"] == wd]
                grokked = any(r["test_acc_final"] > 0.9 for r in cell if np.isfinite(r["test_acc_final"]))
                if grokked:
                    ax.set_facecolor((0.0, 0.8, 0.0, 0.1))
                    for spine in ax.spines.values():
                        spine.set_edgecolor("green")
                        spine.set_linewidth(2.5)

                for r in cell:
                    m = r["metrics"]
                    E = m.get("ode_E_min", np.array([]))
                    r_PR = m.get("ode_r_PR_min_norm", np.array([]))
                    test_acc = m.get("test_acc", np.array([]))
                    test_loss = m.get("test_loss", np.array([]))

                    n = min(len(E), len(r_PR), len(test_acc) if test_acc.size else 10**12, len(test_loss) if test_loss.size else 10**12)
                    n = int(n if np.isfinite(n) else min(len(E), len(r_PR)))
                    E, r_PR = E[:n], r_PR[:n]
                    if test_acc.size:
                        test_acc = test_acc[:n]
                    if test_loss.size:
                        test_loss = test_loss[:n]

                    if n < 2:
                        continue
                    mask = np.isfinite(E) & np.isfinite(r_PR)
                    Ep = E[mask]
                    rp = r_PR[mask]
                    if Ep.size < 2:
                        continue

                    if test_acc.size:
                        tv = test_acc[mask]
                        if np.any(np.isfinite(tv)):
                            lo, hi = np.nanmin(tv), np.nanmax(tv)
                            t = (tv - lo) / (hi - lo) if hi > lo else np.zeros_like(tv)
                        else:
                            t = np.zeros_like(tv)
                    elif test_loss.size:
                        tv = test_loss[mask]
                        if np.any(np.isfinite(tv)):
                            lo, hi = np.nanmin(tv), np.nanmax(tv)
                            t = 1.0 - (tv - lo) / (hi - lo) if hi > lo else np.ones_like(tv)
                        else:
                            t = np.ones_like(tv)
                    else:
                        t = np.linspace(0, 1, len(Ep))

                    ax.scatter(Ep, rp, c=t, cmap=cmap, s=20, alpha=0.9, edgecolors="none")
                    ax.plot(Ep, rp, linewidth=1.2, alpha=0.5, color="gray")

                if np.isfinite(global_E_min) and np.isfinite(global_E_max):
                    ax.set_xlim(global_E_min - E_margin, global_E_max + E_margin)
                if np.isfinite(global_r_min) and np.isfinite(global_r_max):
                    ax.set_ylim(global_r_min - r_margin, global_r_max + r_margin)
                if i_alpha == 0:
                    ax.set_title(f"wd={wd:g}")
                if j_wd == 0:
                    ax.set_ylabel(f"alpha={alpha:g}\nr_PR_min_norm")
                ax.set_xlabel("E_min")
                ax.grid(True, alpha=0.3)

        plt.suptitle("Phase trajectories per grid cell (E_min vs r_PR_min_norm over epochs)", fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 0.94, 0.95])

        cbar_ax = fig.add_axes([0.95, 0.15, 0.02, 0.7])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Test Error (Blue=High, Green=Low)", fontsize=11)

        plt.savefig(out_dir / "summary_E_min_vs_r_PR_min_norm_grid.png", dpi=220, bbox_inches="tight")
        plt.close()

    plot_E_min_vs_r_PR_min_norm_grid()

    # ---- Test/Train accuracy vs epoch plot (colored by alpha/weight_decay) ----
    def plot_accuracy_vs_epoch() -> None:
        fig, (ax_train, ax_test) = plt.subplots(1, 2, figsize=(16, 6))

        alpha_wd_pairs = sorted(set((r["alpha"], r["weight_decay"]) for r in records if np.isfinite(r["alpha"]) and np.isfinite(r["weight_decay"])))
        n_combos = len(alpha_wd_pairs)
        if n_combos == 0:
            plt.close(fig)
            return

        colors = plt.cm.tab20(np.linspace(0, 1, min(n_combos, 20)))
        if n_combos > 20:
            colors2 = plt.cm.tab20c(np.linspace(0, 1, min(n_combos - 20, 20)))
            colors = np.vstack([colors, colors2])
            if n_combos > 40:
                colors3 = plt.cm.Set3(np.linspace(0, 1, n_combos - 40))
                colors = np.vstack([colors, colors3])

        combo_to_color = {pair: colors[i % len(colors)] for i, pair in enumerate(alpha_wd_pairs)}

        # train
        for r in records:
            m = r["metrics"]
            if "train_acc" not in m:
                continue
            epochs = m.get("epoch", np.arange(len(m["train_acc"])))
            epochs, train_acc = align_series(epochs, m["train_acc"])
            mask = np.isfinite(train_acc)
            if np.sum(mask) < 2:
                continue
            pair = (r["alpha"], r["weight_decay"])
            if pair not in combo_to_color:
                continue
            ax_train.plot(epochs[mask], train_acc[mask], color=combo_to_color[pair], alpha=0.7, linewidth=1.2,
                          label=f"α={pair[0]:g}, wd={pair[1]:g}" if n_combos <= 15 else None)

        ax_train.set_xlabel("Epoch")
        ax_train.set_ylabel("Train Accuracy")
        ax_train.set_title("Train Accuracy over Training (colored by α, wd)")
        ax_train.grid(True, alpha=0.3)
        if n_combos <= 15:
            ax_train.legend(fontsize=8, loc="best", ncol=2)

        # test
        for r in records:
            m = r["metrics"]
            if "test_acc" not in m:
                continue
            epochs = m.get("epoch", np.arange(len(m["test_acc"])))
            epochs, test_acc = align_series(epochs, m["test_acc"])
            mask = np.isfinite(test_acc)
            if np.sum(mask) < 2:
                continue
            pair = (r["alpha"], r["weight_decay"])
            if pair not in combo_to_color:
                continue
            ax_test.plot(epochs[mask], test_acc[mask], color=combo_to_color[pair], alpha=0.7, linewidth=1.2,
                         label=f"α={pair[0]:g}, wd={pair[1]:g}" if n_combos <= 15 else None)

        ax_test.set_xlabel("Epoch")
        ax_test.set_ylabel("Test Accuracy")
        ax_test.set_title("Test Accuracy over Training (colored by α, wd)")
        ax_test.grid(True, alpha=0.3)
        if n_combos <= 15:
            ax_test.legend(fontsize=8, loc="best", ncol=2)

        fig.tight_layout()
        fig.savefig(out_dir / "summary_accuracy_vs_epoch.png", dpi=200)
        plt.close(fig)

    plot_accuracy_vs_epoch()

    # ---- Test error and metrics side-by-side plots ----
    def plot_test_error_and_metrics() -> None:
        gate_metric_key = "gate_within_class_hamming"
        gate_metric_label = "Within-Class Hamming Distance"
        if any("gate_mse_within" in r["metrics"] for r in records):
            gate_metric_key = "gate_mse_within"
            gate_metric_label = "Within-Class Gate MSE"

        r_pr_min_key = "ode_r_PR_min_norm" if any("ode_r_PR_min_norm" in r["metrics"] for r in records) else "ode_r_PR_min"
        r_pr_min_label = "r_PR_min (norm)" if r_pr_min_key == "ode_r_PR_min_norm" else "r_PR_min"

        metrics_to_plot = [
            ("gate_effective_rank", "Gate Effective Rank"),
            (gate_metric_key, gate_metric_label),
            ("ode_bottleneck_off", "Bottleneck Off-Diagonal"),
            ("shap_gate_share", "Shapley Gate Share"),
            ("G_S_train", "Gate Stability Train"),
            (r_pr_min_key, r_pr_min_label),
            ("path_effective_rank", "Path Effective Rank"),
        ]

        fig, axes = plt.subplots(2, len(metrics_to_plot), figsize=(4.8 * len(metrics_to_plot), 10))

        alpha_wd_pairs = sorted(set((r["alpha"], r["weight_decay"]) for r in records if np.isfinite(r["alpha"]) and np.isfinite(r["weight_decay"])))
        n_combos = len(alpha_wd_pairs)
        if n_combos == 0:
            plt.close(fig)
            return

        colors = plt.cm.tab20(np.linspace(0, 1, min(n_combos, 20)))
        if n_combos > 20:
            colors2 = plt.cm.tab20c(np.linspace(0, 1, min(n_combos - 20, 20)))
            colors = np.vstack([colors, colors2])
            if n_combos > 40:
                colors3 = plt.cm.Set3(np.linspace(0, 1, n_combos - 40))
                colors = np.vstack([colors, colors3])

        combo_to_color = {pair: colors[i % len(colors)] for i, pair in enumerate(alpha_wd_pairs)}

        global_epoch_min, global_epoch_max = np.inf, -np.inf
        for r in records:
            m = r["metrics"]
            epochs = m.get("epoch", np.array([]))
            if epochs.size > 0:
                epochs_clean = epochs[np.isfinite(epochs) & (epochs > 0)]
                if epochs_clean.size > 0:
                    global_epoch_min = min(global_epoch_min, float(np.min(epochs_clean)))
                    global_epoch_max = max(global_epoch_max, float(np.max(epochs_clean)))

        if not np.isfinite(global_epoch_min) or not np.isfinite(global_epoch_max):
            plt.close(fig)
            return

        epoch_margin = (global_epoch_max - global_epoch_min) * 0.05
        global_epoch_min = max(1.0, global_epoch_min - epoch_margin)
        global_epoch_max = global_epoch_max + epoch_margin

        for col_idx, (metric_key, metric_label) in enumerate(metrics_to_plot):
            ax_test = axes[0, col_idx]
            ax_metric = axes[1, col_idx]

            for alpha, wd in alpha_wd_pairs:
                cell_runs = [r for r in records if r["alpha"] == alpha and r["weight_decay"] == wd]
                for r in cell_runs:
                    m = r["metrics"]
                    if "test_acc" not in m:
                        continue
                    test_acc_vals = m["test_acc"]
                    epochs = m.get("epoch", np.arange(len(test_acc_vals)))
                    epochs, test_acc_vals = align_series(epochs, test_acc_vals)
                    test_err_vals = 1.0 - test_acc_vals
                    mask = np.isfinite(test_err_vals) & (epochs > 0)
                    if np.sum(mask) < 2:
                        continue
                    color = combo_to_color[(alpha, wd)]
                    ax_test.plot(epochs[mask], test_err_vals[mask], color=color, alpha=0.7, linewidth=1.2,
                                 label=f"α={alpha:g}, wd={wd:g}" if (n_combos <= 15 and col_idx == 0) else None)

            for alpha, wd in alpha_wd_pairs:
                cell_runs = [r for r in records if r["alpha"] == alpha and r["weight_decay"] == wd]
                for r in cell_runs:
                    m = r["metrics"]
                    if metric_key not in m:
                        continue
                    metric_vals = m[metric_key]
                    epochs = m.get("epoch", np.arange(len(metric_vals)))
                    epochs, metric_vals = align_series(epochs, metric_vals)
                    mask = np.isfinite(metric_vals) & (epochs > 0)
                    if np.sum(mask) < 2:
                        continue
                    color = combo_to_color[(alpha, wd)]
                    ax_metric.plot(epochs[mask], metric_vals[mask], color=color, alpha=0.7, linewidth=1.2,
                                   label=f"α={alpha:g}, wd={wd:g}" if (n_combos <= 15 and col_idx == 0) else None)

            ax_test.set_xscale("log")
            ax_test.set_xlim(global_epoch_min, global_epoch_max)
            ax_test.set_ylabel("Test Error", fontsize=11)
            ax_test.set_title(f"Test Error\n({metric_label})", fontsize=12)
            ax_test.grid(True, alpha=0.3)
            if col_idx == 0 and n_combos <= 15:
                ax_test.legend(fontsize=7, loc="best", ncol=1)

            ax_metric.set_xscale("log")
            ax_metric.set_xlim(global_epoch_min, global_epoch_max)
            ax_metric.set_xlabel("Epoch (log scale)", fontsize=11)
            ax_metric.set_ylabel(metric_label, fontsize=11)
            ax_metric.set_title(metric_label, fontsize=12)
            ax_metric.grid(True, alpha=0.3)
            if col_idx == 0 and n_combos <= 15:
                ax_metric.legend(fontsize=7, loc="best", ncol=1)

        plt.suptitle("Test Error (top) and Metrics (bottom) - Trajectories colored by (α, wd)", fontsize=14, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.99])
        fig.savefig(out_dir / "summary_test_error_and_metrics.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    plot_test_error_and_metrics()

    # ---- Hazard model + plateau classifier (your code, plus missing wrapper) ----
    def build_hazard_rows_for_run(
        m: Dict[str, np.ndarray],
        feature_keys: List[str],
        grok_thr: float = 0.90,
        grok_patience: int = 3,
        min_epoch: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[float]]:
        if "test_acc" not in m:
            return np.zeros((0, len(feature_keys))), np.zeros((0,)), np.zeros((0,)), None

        test_acc = m["test_acc"]
        epochs = m.get("epoch", np.arange(len(test_acc), dtype=np.float64))
        epochs, test_acc = align_series(epochs, test_acc)

        valid_epoch_mask = np.isfinite(epochs) & (epochs >= min_epoch)
        epochs = epochs[valid_epoch_mask]
        test_acc = test_acc[valid_epoch_mask]

        if epochs.size < 3:
            return np.zeros((0, len(feature_keys))), np.zeros((0,)), np.zeros((0,)), None

        event_idx = first_sustained_crossing(test_acc, grok_thr, patience=grok_patience)
        t_event = float(epochs[event_idx]) if event_idx is not None else None

        if event_idx is None:
            last_i = len(epochs) - 2
        else:
            if event_idx <= 0:
                return np.zeros((0, len(feature_keys))), np.zeros((0,)), np.zeros((0,)), t_event
            last_i = event_idx - 1

        if last_i < 0:
            return np.zeros((0, len(feature_keys))), np.zeros((0,)), np.zeros((0,)), t_event

        X_list, y_list, t_list = [], [], []
        for i in range(0, last_i + 1):
            feat = []
            for k in feature_keys:
                arr = m.get(k, None)
                if arr is None:
                    feat.append(np.nan)
                    continue
                arr2 = arr[valid_epoch_mask]
                if i >= len(arr2) or not np.isfinite(arr2[i]):
                    feat.append(np.nan)
                else:
                    feat.append(float(arr2[i]))
            y = 1.0 if (event_idx is not None and (i + 1) == event_idx) else 0.0
            X_list.append(feat)
            y_list.append(y)
            t_list.append(float(epochs[i]))

        X = np.asarray(X_list, dtype=np.float64)
        y = np.asarray(y_list, dtype=np.float64)
        t = np.asarray(t_list, dtype=np.float64)
        return X, y, t, t_event

    def predict_event_time_from_hazard(epochs_feat: np.ndarray, hazard: np.ndarray) -> float:
        epochs_feat = np.asarray(epochs_feat, dtype=np.float64)
        hazard = np.clip(np.asarray(hazard, dtype=np.float64), 1e-9, 1.0 - 1e-9)
        if hazard.size == 0:
            return float("nan")
        S = 1.0
        p = np.zeros_like(hazard)
        for i in range(hazard.size):
            p[i] = S * hazard[i]
            S *= (1.0 - hazard[i])
        idx = int(np.nanargmax(p))
        return float(epochs_feat[idx])

    def run_grouped_hazard_model(
        feature_keys: List[str],
        grok_thr: float = 0.90,
        grok_patience: int = 3,
        neg_pos_ratio: int = 20,
        n_splits: int = 5,
    ) -> None:
        try:
            from sklearn.pipeline import Pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import GroupKFold
            from sklearn.metrics import roc_auc_score, average_precision_score
        except ImportError:
            print("sklearn not available, skipping grouped hazard model.")
            return

        X_all, y_all, t_all, g_all = [], [], [], []
        run_event_time: Dict[int, Optional[float]] = {}
        run_rows: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for r_idx, r in enumerate(records):
            m = r["metrics"]
            Xr, yr, tr, t_event = build_hazard_rows_for_run(m, feature_keys, grok_thr=grok_thr, grok_patience=grok_patience)
            run_event_time[r_idx] = t_event
            if Xr.shape[0] == 0:
                continue
            run_rows[r_idx] = (Xr, yr, tr)
            X_all.append(Xr)
            y_all.append(yr)
            t_all.append(tr)
            g_all.append(np.full(len(yr), r_idx, dtype=int))

        if not X_all:
            print("No valid hazard rows found.")
            return

        X = np.vstack(X_all)
        y = np.concatenate(y_all)
        t = np.concatenate(t_all)
        groups = np.concatenate(g_all)

        pos = np.where(y == 1.0)[0]
        neg = np.where(y == 0.0)[0]
        if pos.size == 0:
            print("No positive hazard labels found (no grokked runs?).")
            return

        rng = np.random.RandomState(42)
        keep_neg = rng.choice(neg, size=min(neg.size, neg_pos_ratio * pos.size), replace=False)
        keep_idx = np.sort(np.concatenate([pos, keep_neg]))
        X = X[keep_idx]
        y = y[keep_idx]
        t = t[keep_idx]
        groups = groups[keep_idx]

        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")),
        ])

        gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
        aucs, aps = [], []
        pred_event_times: Dict[int, float] = {}
        true_event_times: Dict[int, Optional[float]] = {}

        for tr_idx, te_idx in gkf.split(X, y, groups=groups):
            pipe.fit(X[tr_idx], y[tr_idx])
            p = pipe.predict_proba(X[te_idx])[:, 1]
            y_te = y[te_idx]
            if np.unique(y_te).size == 2:
                aucs.append(roc_auc_score(y_te, p))
                aps.append(average_precision_score(y_te, p))

            test_runs = np.unique(groups[te_idx])
            for run_id in test_runs:
                run_id = int(run_id)
                if run_id not in run_rows:
                    continue
                Xr, _, tr = run_rows[run_id]
                pr = pipe.predict_proba(Xr)[:, 1]
                pred_event_times[run_id] = predict_event_time_from_hazard(tr, pr)
                true_event_times[run_id] = run_event_time.get(run_id, None)

        mean_auc = float(np.mean(aucs)) if aucs else float("nan")
        mean_ap = float(np.mean(aps)) if aps else float("nan")
        print(f"[Grouped hazard CV] mean AUC={mean_auc:.3f}   mean AP={mean_ap:.3f}   (thr={grok_thr}, patience={grok_patience})")

        abs_errs = []
        for run_id, t_true in true_event_times.items():
            if t_true is None or not np.isfinite(t_true):
                continue
            t_pred = pred_event_times.get(run_id, float("nan"))
            if np.isfinite(t_pred):
                abs_errs.append(abs(float(t_pred) - float(t_true)))
        if abs_errs:
            print(f"[Grouped hazard] time-to-event MAE on grokked runs: {float(np.mean(abs_errs)):.1f} epochs")
        else:
            print("[Grouped hazard] No grokked runs in held-out folds for MAE.")

        # Fit on all for early-warning plot
        pipe.fit(X, y)

        aligned_bins = np.linspace(-500, 0, 41)
        bin_centers = 0.5 * (aligned_bins[:-1] + aligned_bins[1:])
        avg_h = np.zeros_like(bin_centers)
        cnt = np.zeros_like(bin_centers)

        for run_id, (Xr, _, tr) in run_rows.items():
            t_event = run_event_time.get(run_id, None)
            if t_event is None or not np.isfinite(t_event):
                continue
            pr = pipe.predict_proba(Xr)[:, 1]
            d = tr - float(t_event)
            mask = np.isfinite(d) & (d <= 0)
            d = d[mask]
            pr = pr[mask]
            if d.size == 0:
                continue
            bi = np.digitize(d, aligned_bins) - 1
            bi = np.clip(bi, 0, len(bin_centers) - 1)
            for j in range(len(d)):
                avg_h[bi[j]] += pr[j]
                cnt[bi[j]] += 1

        with np.errstate(invalid="ignore", divide="ignore"):
            avg_h = np.where(cnt > 0, avg_h / cnt, np.nan)

        plt.figure(figsize=(8, 5))
        msk = np.isfinite(avg_h)
        if np.any(msk):
            plt.plot(bin_centers[msk], avg_h[msk], linewidth=2)
            plt.axvline(0, linestyle="--", linewidth=1)
            plt.xlabel("Time to grokking (epochs)")
            plt.ylabel("Avg predicted hazard")
            plt.title("Early warning: hazard rises approaching grokking")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_dir / "grokking_hazard_early_warning.png", dpi=200)
            plt.close()

    def run_grouped_plateau_classifier(
        feature_keys: List[str],
        grok_thr: float = 0.90,
        grok_patience: int = 3,
        train_thr: float = 0.99,
        train_patience: int = 3,
        delta: int = 200,
        window: int = 200,
        n_splits: int = 5,
    ) -> None:
        try:
            from sklearn.pipeline import Pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import StratifiedKFold
            from sklearn.metrics import roc_auc_score, average_precision_score
        except ImportError:
            print("sklearn not available, skipping plateau classifier.")
            return

        Xr_list, yr_list = [], []

        for r in records:
            m = r["metrics"]
            if "train_acc" not in m or "test_acc" not in m:
                continue

            train_acc = m["train_acc"]
            test_acc = m["test_acc"]
            epochs = m.get("epoch", np.arange(len(train_acc), dtype=np.float64))

            epochs, train_acc = align_series(epochs, train_acc)
            epochs2, test_acc = align_series(epochs, test_acc)
            n = min(len(epochs), len(epochs2))
            epochs = epochs[:n]
            train_acc = train_acc[:n]
            test_acc = test_acc[:n]

            tm_idx = first_sustained_crossing(train_acc, train_thr, patience=train_patience)
            if tm_idx is None:
                continue

            tg_idx = first_sustained_crossing(test_acc, grok_thr, patience=grok_patience)
            y = 1.0 if tg_idx is not None else 0.0

            pred_idx = tm_idx + int(delta)
            if pred_idx < 1 or pred_idx >= n:
                continue

            lo = max(0, pred_idx - int(window))
            hi = pred_idx + 1

            feat = []
            for k in feature_keys:
                arr = m.get(k, None)
                if arr is None:
                    feat.append(np.nan)
                    continue
                arr = arr[:n]
                w = arr[lo:hi]
                w = w[np.isfinite(w)]
                feat.append(float(np.median(w)) if w.size else np.nan)

            Xr_list.append(feat)
            yr_list.append(y)

        if len(Xr_list) < 20:
            print("Not enough runs for plateau classifier.")
            return

        X = np.asarray(Xr_list, dtype=np.float64)
        y = np.asarray(yr_list, dtype=np.float64)
        if np.unique(y).size < 2:
            print("Plateau classifier: only one class present; skipping.")
            return

        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")),
        ])

        skf = StratifiedKFold(n_splits=min(n_splits, int(np.sum(y == 0)), int(np.sum(y == 1))), shuffle=True, random_state=42)
        aucs, aps = [], []
        for tr, te in skf.split(X, y):
            pipe.fit(X[tr], y[tr])
            p = pipe.predict_proba(X[te])[:, 1]
            if np.unique(y[te]).size == 2:
                aucs.append(roc_auc_score(y[te], p))
                aps.append(average_precision_score(y[te], p))

        print(f"[Plateau classifier] mean AUC={float(np.mean(aucs)):.3f}  mean AP={float(np.mean(aps)):.3f} "
              f"(train_thr={train_thr}, delta={delta}, window={window})")

    # This function was missing in your script; now it exists so the call works.
    def plot_grokking_hazard_model() -> None:
        hazard_features = [
            "ode_bottleneck_off",
            "ode_coherence",
            "ode_remainder",
            "ode_mobility_mean",
            "gate_effective_rank",
            "gate_within_class_hamming",
            "shap_gate_share",
            "G_S_train",
        ]
        plateau_features = [
            "ode_bottleneck_off",
            "gate_effective_rank",
            "gate_hamming_gap",
            "G_S_train",
            "ode_coherence",
            "ode_remainder",
            "shap_gate_share",
        ]

        run_grouped_plateau_classifier(
            feature_keys=plateau_features,
            grok_thr=0.90,
            grok_patience=3,
            train_thr=0.99,
            train_patience=3,
            delta=200,
            window=200,
            n_splits=5,
        )
        run_grouped_hazard_model(
            feature_keys=hazard_features,
            grok_thr=0.90,
            grok_patience=3,
            neg_pos_ratio=20,
            n_splits=5,
        )

    if args.predict:
        plot_grokking_hazard_model()

    print(f"Saved summary to: {out_dir}")


if __name__ == "__main__":
    main()
