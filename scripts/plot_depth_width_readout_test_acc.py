#!/usr/bin/env python3
"""
Plot depth/width heatmaps of test accuracy from a depth/width sweep JSON.

Supports the sweep JSON format produced by:
  gate_readout/ffnn_modular/svhn_depth_width_gate_sweep.py

Example:
  python scripts/plot_depth_width_readout_test_acc.py \
    --input runs/svhn_depth_width_gate_sweep/results.json \
    --output runs/svhn_depth_width_gate_sweep/depth_width_test_acc_heatmap.png \
    --uw-tags standard,var0p1
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def _parse_csv(s: str) -> List[str]:
    return [t.strip() for t in str(s).split(",") if t.strip()]


def _safe_float(x):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if np.isnan(v):
        return None
    return v


def _load_grids(path: Path, selected_tags: List[str]):
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if "results" not in obj or not isinstance(obj["results"], dict):
        raise ValueError("Expected JSON with top-level key 'results'.")

    tags_all = list(obj["results"].keys())
    if selected_tags:
        missing = [t for t in selected_tags if t not in tags_all]
        if missing:
            raise ValueError(f"Selected tag(s) not found: {missing}. Available tags: {tags_all}")
        tags = selected_tags
    else:
        tags = tags_all

    # Collect shared axes.
    depths_set = set()
    widths_set = set()
    for tag in tags:
        for rec in obj["results"].get(tag, {}).values():
            d = rec.get("depth")
            w = rec.get("width")
            if d is not None and w is not None:
                depths_set.add(int(d))
                widths_set.add(int(w))
    depths = sorted(depths_set)
    widths = sorted(widths_set)
    if not depths or not widths:
        raise ValueError("No depth/width pairs found in selected tags.")

    d_to_i = {d: i for i, d in enumerate(depths)}
    w_to_i = {w: i for i, w in enumerate(widths)}

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for tag in tags:
        entries = obj["results"].get(tag, {})
        full_nn = np.full((len(widths), len(depths)), np.nan, dtype=np.float64)
        gate_kernel = np.full((len(widths), len(depths)), np.nan, dtype=np.float64)

        for rec in entries.values():
            depth = rec.get("depth")
            width = rec.get("width")
            if depth is None or width is None:
                continue
            d = int(depth)
            w = int(width)

            nn_test = _safe_float(rec.get("nn", {}).get("test_acc"))
            gate_test = _safe_float(rec.get("gate_readout", {}).get("whole", {}).get("test_acc"))

            wi = w_to_i[w]
            di = d_to_i[d]
            if nn_test is not None:
                full_nn[wi, di] = nn_test
            if gate_test is not None:
                gate_kernel[wi, di] = gate_test

        out[tag] = {"full_nn": full_nn, "gate_kernel": gate_kernel}

    return out, depths, widths


def _plot(grids_by_tag, depths: List[int], widths: List[int], out_path: Path, title: str):
    tags = list(grids_by_tag.keys())
    n_rows = max(1, len(tags))
    n_cols = 2
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.2 * n_cols, 3.8 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#eaeaea")

    mappable = None
    for r, tag in enumerate(tags):
        gate = grids_by_tag[tag]["gate_kernel"]
        full = grids_by_tag[tag]["full_nn"]

        ax0 = axes[r][0]
        ax1 = axes[r][1]

        im0 = ax0.imshow(gate, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
        im1 = ax1.imshow(full, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
        mappable = im1

        ax0.set_title(f"{tag}: gate kernel")
        ax1.set_title(f"{tag}: full nn")
        ax0.set_ylabel("Width")

    xticks = np.arange(len(depths))
    yticks = np.arange(len(widths))
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r][c]
            ax.set_xticks(xticks)
            ax.set_xticklabels([str(d) for d in depths], rotation=0)
            ax.set_yticks(yticks)
            ax.set_yticklabels([str(w) for w in widths])
            if r == n_rows - 1:
                ax.set_xlabel("Depth")

    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.95, pad=0.02)
        cbar.set_label("Test accuracy")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Plot depth-x-width heatmaps of test accuracy for gate kernel and full NN across selected parameterization tags."
    )
    ap.add_argument("--input", type=Path, required=True, help="Path to sweep results JSON")
    ap.add_argument("--output", type=Path, required=True, help="Output PNG path")
    ap.add_argument(
        "--uw-tags",
        type=str,
        default="",
        help="Comma-separated parameterization tags to include (e.g., 'standard,var0p1'). "
        "If omitted, include all tags in JSON['results'].",
    )
    ap.add_argument(
        "--title",
        type=str,
        default="Depth vs Width Test Accuracy Heatmaps",
        help="Figure title",
    )
    args = ap.parse_args()

    selected_tags = _parse_csv(args.uw_tags) if args.uw_tags else []
    grids_by_tag, depths, widths = _load_grids(args.input, selected_tags)
    _plot(grids_by_tag, depths, widths, args.output, args.title)

    print(f"Wrote plot: {args.output}")
    print(f"Included tags: {list(grids_by_tag.keys())}")


if __name__ == "__main__":
    main()
