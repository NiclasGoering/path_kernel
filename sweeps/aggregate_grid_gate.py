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
    ap.add_argument("--wd_key", type=str, default="training.weight_decay_w", help="Config key for weight_decay (W).")
    ap.add_argument("--lr_u_key", type=str, default="training.lr_u", help="Config key for gate LR.")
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

        wd = float(get_cfg(cfg, args.wd_key) or cfg.get("training", {}).get("weight_decay_w", float("nan")))
        lr_u = float(get_cfg(cfg, args.lr_u_key) or cfg.get("training", {}).get("lr_u", float("nan")))
        seed = int(cfg.get("seed", -1))

        m = read_metrics_csv(rd / "metrics.csv")

        G_S_train_final = last_finite(m["G_S_train"]) if "G_S_train" in m else float("nan")
        test_acc_final = last_finite(m["test_acc"]) if "test_acc" in m else float("nan")
        G_V_mean = safe_nanmean(m.get("G_V_cka", np.array([np.nan])))
        gate_rank_final = last_finite(m["gate_rank"]) if "gate_rank" in m else float("nan")

        S_train_final = last_finite(m["S_train"]) if "S_train" in m else float("nan")
        V_cka_mean = safe_nanmean(m.get("V_cka", np.array([np.nan])))
        path_rank_final = last_finite(m["path_rank"]) if "path_rank" in m else float("nan")

        gate_effective_rank_final = last_finite(m["gate_effective_rank"]) if "gate_effective_rank" in m else float("nan")
        path_effective_rank_final = last_finite(m["path_effective_rank"]) if "path_effective_rank" in m else float("nan")
        hidden_effective_rank_final = last_finite(m["hidden_effective_rank"]) if "hidden_effective_rank" in m else float("nan")

        G_S_geo_train_final = last_finite(m["G_S_geo_train"]) if "G_S_geo_train" in m else float("nan")
        G_S_geo_gap_final = last_finite(m["G_S_geo_gap"]) if "G_S_geo_gap" in m else float("nan")
        G_S_geo_gap_train_final = last_finite(m["G_S_geo_gap_train"]) if "G_S_geo_gap_train" in m else float("nan")

        ode_bottleneck_cent_final = last_finite(m["ode_bottleneck_cent"]) if "ode_bottleneck_cent" in m else float("nan")
        ode_bottleneck_off_final = last_finite(m["ode_bottleneck_off"]) if "ode_bottleneck_off" in m else float("nan")
        ode_bottleneck_norm_final = last_finite(m["ode_bottleneck_norm"]) if "ode_bottleneck_norm" in m else float("nan")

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

        gate_circulant_error_final = last_finite(m["gate_circulant_error"]) if "gate_circulant_error" in m else float("nan")
        gate_toeplitz_error_final = last_finite(m["gate_toeplitz_error"]) if "gate_toeplitz_error" in m else float("nan")
        gate_sum_effective_rank_final = last_finite(m["gate_sum_effective_rank"]) if "gate_sum_effective_rank" in m else float("nan")

        records.append({
            "run_dir": str(rd),
            "weight_decay_w": wd,
            "lr_u": lr_u,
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

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "metrics"} for r in records], f, indent=2)

    wds = [r["weight_decay_w"] for r in records]
    lrus = [r["lr_u"] for r in records]
    wds_log = [math.log10(max(1e-12, wd)) for wd in wds]
    lrus_log = [math.log10(max(1e-12, lr)) for lr in lrus]

    _ = _norm01(wds_log)
    _ = _norm01(lrus_log)

    xs = wds_log
    ys = lrus_log
    test_errors = [1.0 - r["test_acc_final"] for r in records]

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(xs, ys, c=test_errors, cmap="viridis_r", s=60, edgecolors="k", linewidths=0.5)
    plt.colorbar(sc, label="Final test error (1 - acc)")
    plt.xlabel("log10(weight_decay_w)")
    plt.ylabel("log10(lr_u)")
    plt.title("Gate sweep: weight decay vs gate LR (colored by test error)")
    plt.tight_layout()
    plt.savefig(out_dir / "phase_scatter_rgb.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
