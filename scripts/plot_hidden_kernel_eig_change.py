#!/usr/bin/env python3
"""
Plot hidden-kernel diagnostics from results.json:
  1) top_eigenvalue trajectories + changes
  2) kernel_mse trajectories + changes (log-scale by default)

Usage:
  python scripts/plot_hidden_kernel_eig_change.py --json /path/to/results.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot hidden-kernel eigenvalue and kernel-MSE changes.")
    ap.add_argument("--json", required=True, help="Path to results.json")
    ap.add_argument(
        "--out",
        default=None,
        help="Output png path (default: <json_dir>/hidden_kernel_topeig_change.png)",
    )
    ap.add_argument(
        "--mse-out",
        default=None,
        help="Output png path for kernel MSE figure (default: <json_dir>/hidden_kernel_mse_change.png)",
    )
    ap.add_argument(
        "--log-mse",
        default=True,
        type=lambda v: str(v).lower() in {"1", "true", "t", "yes", "y"},
        help="Use log y-axis for kernel MSE trajectory panel (default: true).",
    )
    return ap.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_ckpt_threshold(key: str) -> float:
    m = re.search(r"trainacc_(\d+)", key)
    if not m:
        return float("inf")
    return float(m.group(1)) / 100.0


def site_sort_key(site: str) -> Tuple[int, str]:
    m = re.search(r"\.(\d+)$", site)
    if m:
        return (int(m.group(1)), site)
    return (10**9, site)


def collect_metric(
    results: Dict,
    metric_key: str,
) -> Tuple[List[str], List[str], Dict[str, Dict[str, Dict[str, float]]], List[str]]:
    checkpoints = results.get("checkpoints", {})
    if not isinstance(checkpoints, dict) or not checkpoints:
        raise ValueError("No checkpoints found in results.json.")

    ckpt_keys = sorted(checkpoints.keys(), key=parse_ckpt_threshold)
    by_ckpt: Dict[str, Dict[str, Dict[str, float]]] = {}
    all_sites = set()
    conditions_found = set()

    for ck in ckpt_keys:
        hkd = checkpoints.get(ck, {}).get("hidden_kernel_diagnostics", {})
        per_site = hkd.get("per_site", {})
        if not isinstance(per_site, dict) or not per_site:
            continue
        by_ckpt[ck] = {}
        for site, site_info in per_site.items():
            metric_vals = site_info.get(metric_key, {})
            if not isinstance(metric_vals, dict):
                continue
            row: Dict[str, float] = {}
            for cond, val in metric_vals.items():
                try:
                    row[cond] = float(val)
                    conditions_found.add(cond)
                except (TypeError, ValueError):
                    pass
            if row:
                by_ckpt[ck][site] = row
                all_sites.add(site)

    if not by_ckpt:
        raise ValueError(f"No hidden_kernel_diagnostics.*.{metric_key} fields found.")

    sites = sorted(all_sites, key=site_sort_key)
    preferred_cond_order = [
        "actual",
        "gate_scrambled",
        "weight_scrambled",
        "actual_vs_gate_scrambled",
        "actual_vs_weight_scrambled",
        "gate_scrambled_vs_weight_scrambled",
    ]
    conditions = [c for c in preferred_cond_order if c in conditions_found]
    for c in sorted(conditions_found):
        if c not in conditions:
            conditions.append(c)
    return list(by_ckpt.keys()), sites, by_ckpt, conditions


def plot_top_eig_changes(
    ckpt_keys: List[str],
    sites: List[str],
    by_ckpt: Dict[str, Dict[str, Dict[str, float]]],
    conditions: List[str],
    out_path: Path,
) -> None:
    cond_colors = {
        "actual": "#1f77b4",
        "gate_scrambled": "#2ca02c",
        "weight_scrambled": "#ff7f0e",
    }

    x = np.arange(len(sites))
    site_labels = sites

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4))

    # Left: top eigenvalue by layer for each checkpoint+condition
    line_styles = ["-", "--", ":", "-."]
    for i_ck, ck in enumerate(ckpt_keys):
        style = line_styles[i_ck % len(line_styles)]
        for cond in conditions:
            ys = []
            for s in sites:
                ys.append(by_ckpt.get(ck, {}).get(s, {}).get(cond, np.nan))
            ax1.plot(
                x,
                ys,
                linestyle=style,
                marker="o",
                linewidth=1.8,
                markersize=4,
                color=cond_colors.get(cond, None),
                label=f"{ck} | {cond}",
                alpha=0.95,
            )

    ax1.set_title("Top Eigenvalue per Hidden Layer")
    ax1.set_xticks(x)
    ax1.set_xticklabels(site_labels, rotation=30, ha="right")
    ax1.set_ylabel("Top eigenvalue")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    # Right: change (last - first) per layer, grouped by condition
    first_ck = ckpt_keys[0]
    last_ck = ckpt_keys[-1]
    n_cond = max(1, len(conditions))
    width = 0.22
    offsets = (np.arange(n_cond) - (n_cond - 1) / 2.0) * width

    for i_cond, cond in enumerate(conditions):
        deltas = []
        for s in sites:
            v0 = by_ckpt.get(first_ck, {}).get(s, {}).get(cond, np.nan)
            v1 = by_ckpt.get(last_ck, {}).get(s, {}).get(cond, np.nan)
            deltas.append(v1 - v0 if np.isfinite(v0) and np.isfinite(v1) else np.nan)
        ax2.bar(
            x + offsets[i_cond],
            deltas,
            width=width,
            color=cond_colors.get(cond, None),
            edgecolor="black",
            linewidth=0.4,
            label=cond,
        )

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_title(f"Change in Top Eigenvalue ({last_ck} - {first_ck})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(site_labels, rotation=30, ha="right")
    ax2.set_ylabel("Delta top eigenvalue")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(fontsize=9)

    fig.suptitle("Hidden Kernel Eigenvalue Dynamics")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_kernel_mse_changes(
    ckpt_keys: List[str],
    sites: List[str],
    by_ckpt: Dict[str, Dict[str, Dict[str, float]]],
    conditions: List[str],
    out_path: Path,
    log_mse: bool = True,
) -> None:
    cond_colors = {
        "actual_vs_gate_scrambled": "#9467bd",
        "actual_vs_weight_scrambled": "#d62728",
        "gate_scrambled_vs_weight_scrambled": "#8c564b",
    }
    first_ck = ckpt_keys[0]
    last_ck = ckpt_keys[-1]
    x = np.arange(len(sites))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)

    n_cond = max(1, len(conditions))
    width = 0.22
    offsets = (np.arange(n_cond) - (n_cond - 1) / 2.0) * width

    for i_cond, cond in enumerate(conditions):
        vals_first = [by_ckpt.get(first_ck, {}).get(s, {}).get(cond, np.nan) for s in sites]
        vals_last = [by_ckpt.get(last_ck, {}).get(s, {}).get(cond, np.nan) for s in sites]

        ax1.bar(
            x + offsets[i_cond],
            vals_first,
            width=width,
            color=cond_colors.get(cond, None),
            edgecolor="black",
            linewidth=0.4,
            label=cond,
        )
        ax2.bar(
            x + offsets[i_cond],
            vals_last,
            width=width,
            color=cond_colors.get(cond, None),
            edgecolor="black",
            linewidth=0.4,
            label=cond,
        )

    if log_mse:
        ax1.set_yscale("log")
        ax2.set_yscale("log")

    ax1.set_title(f"Kernel MSE (normalized) at {first_ck}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sites, rotation=30, ha="right")
    ax1.set_ylabel("Kernel MSE (normalized)")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title(f"Kernel MSE (normalized) at {last_ck}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites, rotation=30, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Hidden Kernel MSE (Normalized Values)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    json_path = Path(args.json).expanduser().resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"JSON not found: {json_path}")

    results = load_json(json_path)
    ckpt_keys, sites, eig_by_ckpt, eig_conditions = collect_metric(results, "top_eigenvalue")
    mse_metric_used = "kernel_mse_normalized"
    try:
        _, _, mse_by_ckpt, mse_conditions = collect_metric(results, mse_metric_used)
    except ValueError:
        mse_metric_used = "kernel_mse"
        _, _, mse_by_ckpt, mse_conditions = collect_metric(results, mse_metric_used)

    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else json_path.parent / "hidden_kernel_topeig_change.png"
    )
    plot_top_eig_changes(ckpt_keys, sites, eig_by_ckpt, eig_conditions, out_path)
    mse_out_path = (
        Path(args.mse_out).expanduser().resolve()
        if args.mse_out
        else json_path.parent / "hidden_kernel_mse_change.png"
    )
    plot_kernel_mse_changes(
        ckpt_keys=ckpt_keys,
        sites=sites,
        by_ckpt=mse_by_ckpt,
        conditions=mse_conditions,
        out_path=mse_out_path,
        log_mse=bool(args.log_mse),
    )

    print(f"Saved plot: {out_path}")
    print(f"Saved plot: {mse_out_path}")
    print(f"Checkpoints used: {', '.join(ckpt_keys)}")
    print(f"Sites: {', '.join(sites)}")
    print(f"Kernel MSE metric used: {mse_metric_used}")


if __name__ == "__main__":
    main()
