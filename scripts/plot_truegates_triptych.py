#!/usr/bin/env python3
"""
Triptych bar plot for true-gates probe results.

Usage:
  python scripts/plot_truegates_triptych.py --json /path/to/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot triptych bars from true-gates results.json")
    ap.add_argument("--json", required=True, help="Path to results.json")
    ap.add_argument(
        "--out",
        default=None,
        help="Output .png path (default: <json_dir>/triptych_probe_bars.png)",
    )
    ap.add_argument(
        "--high-target",
        type=float,
        default=1.0,
        help="Preferred high train-accuracy trigger (default: 1.0). Falls back to >=0.9.",
    )
    return ap.parse_args()


def load_results(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_threshold_from_key(k: str) -> float:
    # Keys are typically like: trainacc_010, trainacc_050, trainacc_075, trainacc_100
    if "_" not in k:
        return np.nan
    raw = k.split("_")[-1]
    try:
        return float(raw) / 100.0
    except ValueError:
        return np.nan


def pick_checkpoints_low_high(checkpoints: Dict, high_target: float) -> List[Tuple[str, float]]:
    keyed = []
    for k in checkpoints.keys():
        t = parse_threshold_from_key(k)
        if not np.isnan(t):
            keyed.append((k, t))
    if not keyed:
        raise ValueError("No trainacc_* checkpoints found.")

    keyed.sort(key=lambda x: x[1])
    low = keyed[0]
    high_candidates = [kt for kt in keyed if kt[1] >= high_target]
    if high_candidates:
        high = high_candidates[0]
    else:
        high_90 = [kt for kt in keyed if kt[1] >= 0.9]
        high = high_90[0] if high_90 else keyed[-1]

    # preserve requested order: init-ish, high
    return [low, high]


def get_nested(d: Dict, path: List[str]) -> float:
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return np.nan
        cur = cur[p]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return np.nan


def extract_panel_values(ckpt: Dict) -> Dict[str, Dict[str, List[float]]]:
    # Three conditions per family: clean, mag-scrambled, gate-scrambled
    # Keep both full and rp512 where available.
    out = {
        "model_test": {
            "full": [
                get_nested(ckpt, ["baseline", "test_acc"]),
                get_nested(ckpt, ["mag_scrambled_eval", "test_acc"]),
                get_nested(ckpt, ["gate_scrambled_eval", "test_acc"]),
            ],
            "rp512": [np.nan, np.nan, np.nan],
        },
        "gates": {
            "full": [
                get_nested(ckpt, ["probes", "gates_cont_full", "test_acc"]),
                get_nested(ckpt, ["probes_scrambled", "gates_cont_full", "test_acc"]),
                get_nested(ckpt, ["probes_gate_scrambled", "gates_cont_full", "test_acc"]),
            ],
            "rp512": [
                get_nested(ckpt, ["probes", "gates_cont_rp512", "test_acc"]),
                get_nested(ckpt, ["probes_scrambled", "gates_cont_rp512", "test_acc"]),
                get_nested(ckpt, ["probes_gate_scrambled", "gates_cont_rp512", "test_acc"]),
            ],
        },
        "magnitude": {
            "full": [
                get_nested(ckpt, ["probes", "mag_posfrac_full", "test_acc"]),
                get_nested(ckpt, ["probes_scrambled", "mag_posfrac_full", "test_acc"]),
                get_nested(ckpt, ["probes_gate_scrambled", "mag_posfrac_full", "test_acc"]),
            ],
            "rp512": [
                get_nested(ckpt, ["probes", "mag_posfrac_rp512", "test_acc"]),
                get_nested(ckpt, ["probes_scrambled", "mag_posfrac_rp512", "test_acc"]),
                get_nested(ckpt, ["probes_gate_scrambled", "mag_posfrac_rp512", "test_acc"]),
            ],
        },
        "linear_weights": {
            "full": [
                get_nested(ckpt, ["probes", "linear_penult", "test_acc"]),
                get_nested(ckpt, ["probes_scrambled", "linear_penult", "test_acc"]),
                get_nested(ckpt, ["probes_gate_scrambled", "linear_penult", "test_acc"]),
            ],
            "rp512": [np.nan, np.nan, np.nan],
        },
    }
    return out


def shade_color(base_hex: str, blend_with_white: float) -> Tuple[float, float, float]:
    # blend_with_white in [0,1], larger => lighter
    r, g, b = to_rgb(base_hex)
    rw = r + (1.0 - r) * blend_with_white
    gw = g + (1.0 - g) * blend_with_white
    bw = b + (1.0 - b) * blend_with_white
    return (rw, gw, bw)


def draw_triptych(results: Dict, selected: List[Tuple[str, float]], out_path: Path) -> None:
    family_order = ["model_test", "gates", "magnitude", "linear_weights"]
    family_labels = ["Model test", "Gates", "Magnitude", "Linear weights"]

    variant_labels = ["Clean", "Mag-scramble", "Gate-scramble"]
    # one base color per family
    base_colors = {
        "model_test": "#1f77b4",
        "gates": "#2ca02c",
        "magnitude": "#ff7f0e",
        "linear_weights": "#9467bd",
    }
    # same family color, 3 shades
    shade_amounts = [0.0, 0.25, 0.5]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True)
    if len(selected) != 2:
        raise ValueError("Expected exactly 2 selected checkpoints.")

    for i_ax, (ax, (ckpt_key, thr)) in enumerate(zip(axes, selected)):
        ckpt = results["checkpoints"][ckpt_key]
        panel = extract_panel_values(ckpt)

        # Tight category packing: no extra whitespace between family groups.
        bar_thickness = 0.12
        group_step = 3.0 * bar_thickness
        y = np.arange(len(family_order)) * group_step

        for j in range(3):
            vals_full = [panel[f]["full"][j] for f in family_order]
            vals_rp = [panel[f]["rp512"][j] for f in family_order]
            bar_colors = [
                shade_color(base_colors[f], shade_amounts[j]) for f in family_order
            ]
            ax.barh(
                y + (j - 1) * bar_thickness,
                vals_full,
                height=bar_thickness,
                color=bar_colors,
                edgecolor="black",
                linewidth=0.4,
                alpha=0.5,
            )
            # Overlay projected-512 values in dashed style where available.
            ax.barh(
                y + (j - 1) * bar_thickness,
                vals_rp,
                height=bar_thickness,
                color="none",
                edgecolor=bar_colors,
                linewidth=1.2,
                linestyle="--",
                alpha=0.5,
            )

        title = f"{ckpt_key} (train≈{thr:.2f}, epoch={ckpt.get('epoch', 'NA')})"
        ax.set_title(title, fontsize=10)
        ax.set_yticks(y)
        ax.set_yticklabels(family_labels)
        ax.set_xlim(0.0, 1.0)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.set_ylim(y[0] - 0.18, y[-1] + 0.18)

        # For the 0.1-ish panel, show family labels on the right in family colors.
        if i_ax == 0:
            ax.tick_params(axis="y", labelleft=False)
            ax_r = ax.twinx()
            ax_r.set_ylim(ax.get_ylim())
            ax_r.set_yticks(y)
            ax_r.set_yticklabels(family_labels)
            ax_r.tick_params(axis="y", right=True, labelright=True, left=False, labelleft=False)
            for tick_label, fam in zip(ax_r.get_yticklabels(), family_order):
                tick_label.set_color(base_colors[fam])

    axes[-1].set_xlabel("Test accuracy")

    # Family legend (base colors)
    family_handles = [
        Patch(facecolor=base_colors[f], edgecolor="black", linewidth=0.4, label=l)
        for f, l in zip(family_order, family_labels)
    ]
    # Variant legend (shade meaning)
    gray_base = "#555555"
    variant_handles = [
        Patch(
            facecolor=shade_color(gray_base, shade_amounts[i]),
            edgecolor="black",
            linewidth=0.4,
            alpha=0.5,
            label=variant_labels[i],
        )
        for i in range(3)
    ]
    style_handles = [
        Patch(facecolor="#777777", edgecolor="black", linewidth=0.8, alpha=0.5, label="Full"),
        Patch(facecolor="none", edgecolor="black", linewidth=1.2, linestyle="--", alpha=0.5, label="RP512"),
    ]

    leg1 = fig.legend(
        handles=family_handles,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.05),
        frameon=False,
        title="Families",
    )
    fig.add_artist(leg1)
    fig.legend(
        handles=variant_handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        title="Conditions (shade)",
    )
    fig.legend(
        handles=style_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 1.045),
        frameon=False,
        title="Feature dim",
    )

    fig.suptitle("True-gates probes: clean vs scrambles across training milestones", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    json_path = Path(args.json).expanduser().resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"JSON not found: {json_path}")

    results = load_results(json_path)
    if "checkpoints" not in results or not isinstance(results["checkpoints"], dict):
        raise ValueError("Invalid results.json: missing dict field 'checkpoints'.")

    selected = pick_checkpoints_low_high(results["checkpoints"], high_target=args.high_target)
    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else json_path.parent / "triptych_probe_bars.png"
    )
    draw_triptych(results, selected, out_path)
    print(f"Saved plot: {out_path}")
    print("Selected checkpoints:", ", ".join([f"{k}(~{t:.2f})" for k, t in selected]))


if __name__ == "__main__":
    main()
