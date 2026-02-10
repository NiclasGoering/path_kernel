#!/usr/bin/env python3
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_run(path: str) -> Tuple[str, List[Dict]]:
    with open(path, "r") as f:
        data = json.load(f)
    run_id = data.get("run_id") or os.path.basename(path)
    history = data.get("history") or []
    return run_id, history


def extract_series(history: List[Dict]) -> Dict[str, List[float]]:
    epochs = [row.get("epoch") for row in history]
    train_acc = [row.get("train_acc") for row in history]
    test_acc = [row.get("test_acc") for row in history]
    routing_ratio = [
        (row.get("routing_complexity") or {}).get("ratio") for row in history
    ]
    spectral_norm_max = [row.get("spectral_norm_max") for row in history]
    relu_path_norm = [row.get("relu_path_norm") for row in history]

    reg_mags = {}
    for row in history:
        mags = row.get("reg_mags") or {}
        for k, v in mags.items():
            reg_mags.setdefault(k, []).append(v)

    return {
        "epoch": epochs,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "reg_mags": reg_mags,
        "routing_ratio": routing_ratio,
        "spectral_norm_max": spectral_norm_max,
        "relu_path_norm": relu_path_norm,
    }


def plot_run(ax_acc, ax_reg, ax_route, ax_norm, title: str, series: Dict[str, List[float]]):
    epochs = series["epoch"]
    ax_acc.plot(epochs, series["train_acc"], label="train_acc", color="#1f77b4")
    ax_acc.plot(epochs, series["test_acc"], label="test_acc", color="#ff7f0e")
    ax_acc.set_title(title)
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.grid(True, alpha=0.2)
    ax_acc.legend(loc="lower right", fontsize=8)

    reg_colors = {
        "reg1_gate_repulsion": "#2ca02c",
        "reg2_code_imprint": "#d62728",
        "reg3_grad_desync": "#9467bd",
        "reg5_excl_lasso": "#8c564b",
    }
    for k, v in series["reg_mags"].items():
        color = reg_colors.get(k, None)
        ax_reg.plot(epochs, v, label=k, color=color)
    ax_reg.set_xlabel("epoch")
    ax_reg.set_ylabel("reg magnitude")
    ax_reg.grid(True, alpha=0.2)
    if series["reg_mags"]:
        ax_reg.legend(loc="upper right", fontsize=8)

    ax_route.plot(epochs, series["routing_ratio"], label="routing_ratio", color="#17becf")
    ax_route.set_xlabel("epoch")
    ax_route.set_ylabel("compressed_bits / uncompressed_bits")
    ax_route.grid(True, alpha=0.2)
    ax_route.legend(loc="upper right", fontsize=8)

    ax_norm.plot(epochs, series["spectral_norm_max"], label="spectral_norm_max", color="#e377c2")
    ax_norm.plot(epochs, series["relu_path_norm"], label="relu_path_norm", color="#7f7f7f")
    ax_norm.set_xlabel("epoch")
    ax_norm.set_ylabel("norms (log)")
    ax_norm.set_yscale("log")
    ax_norm.grid(True, alpha=0.2)
    ax_norm.legend(loc="upper right", fontsize=8)


def _extract_layer_weights(state: Dict[str, torch.Tensor]) -> List[Tuple[str, np.ndarray]]:
    items = []
    for k, v in state.items():
        if not k.endswith(".weight"):
            continue
        if "fcs" in k or "head" in k:
            w = v.detach().cpu().numpy()
            items.append((k, w))
    return items


def _log_scale_weights(w: np.ndarray) -> np.ndarray:
    """Signed log scale to reveal structure in weight matrices with wide value range."""
    signed = np.sign(w)
    mag = np.abs(w)
    mag = np.maximum(mag, 1e-12)  # avoid log(0)
    return signed * np.log1p(mag)


def save_weight_plots(run_dir: str, run_id: str, out_dir: str) -> None:
    init_path = os.path.join(run_dir, "model_init.pt")
    final_path = os.path.join(run_dir, "model_final.pt")
    if not (os.path.exists(init_path) and os.path.exists(final_path)):
        return

    init_ckpt = torch.load(init_path, map_location="cpu")
    final_ckpt = torch.load(final_path, map_location="cpu")
    init_state = init_ckpt.get("model_state") or {}
    final_state = final_ckpt.get("model_state") or {}

    init_weights = _extract_layer_weights(init_state)
    final_weights = dict(_extract_layer_weights(final_state))

    # Collect layers that exist in both init and final
    layers = [(name, w_init, final_weights.get(name)) for name, w_init in init_weights]
    layers = [(n, wi, wf) for n, wi, wf in layers if wf is not None]
    if not layers:
        return

    # Apply log scale for better contrast
    log_init = [_log_scale_weights(w) for _, w, _ in layers]
    log_final = [_log_scale_weights(w) for _, _, w in layers]
    vmax = max(float(np.abs(li).max()) for li in log_init + log_final)
    vmax = max(vmax, 1e-12)
    vmin = -vmax

    nrows = len(layers)
    fig, axes = plt.subplots(nrows=nrows, ncols=2, figsize=(8, 2.5 * nrows), squeeze=False)
    for i, (name, w_init, w_final) in enumerate(layers):
        axes[i][0].imshow(log_init[i], aspect="auto", cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[i][0].set_title(f"{name} (init)")
        axes[i][0].set_xlabel("in")
        axes[i][0].set_ylabel("out")

        axes[i][1].imshow(log_final[i], aspect="auto", cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[i][1].set_title(f"{name} (final)")
        axes[i][1].set_xlabel("in")
        axes[i][1].set_ylabel("out")

    fig.suptitle(f"{run_id} | weights (log-scaled)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{run_id}_all_weights.png"
    fig.savefig(os.path.join(out_dir, fname), dpi=150)
    plt.close(fig)


def main():
    # Configure here
    ROOTS = [
        "/home/goring/path_kernel/runs_bundle_062_reg_10",
        "/home/goring/path_kernel/runs_bundle_062_reg_free",
        "/home/goring/path_kernel/runs_bundle_062_reg_1and3",

    ]
    ROOT_TITLES = {
        "/home/goring/path_kernel/runs_bundle_062_reg_10": "reg10",
        "/home/goring/path_kernel/runs_bundle_062_reg_free": "free",
        "/home/goring/path_kernel/runs_bundle_062_reg_1and3": "reg1 and reg3",
    }
    EXCLUDE_DIRS = {
        "__pycache__",
        ".git",
    }
    OUT = "/home/goring/path_kernel/weight_plots/0602plots.png"
    OUT_WEIGHTS = "/home/goring/path_kernel/weight_plots"
    FIG_TITLE = "Run Accuracy and Regularization"
    DPI = 150

    paths: List[Tuple[str, str]] = []
    for root in ROOTS:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for p in root_path.rglob("*.json"):
            if any(part in EXCLUDE_DIRS for part in p.parts):
                continue
            paths.append((str(p), root))

    if not paths:
        raise SystemExit("No JSON runs found.")

    runs = []
    for path, root in sorted(paths):
        run_id, history = load_run(path)
        if not history:
            continue
        runs.append((path, root, run_id, extract_series(history)))

    n = len(runs)
    fig, axes = plt.subplots(nrows=n, ncols=4, figsize=(18, 3.6 * n), squeeze=False)
    if FIG_TITLE:
        fig.suptitle(FIG_TITLE, fontsize=14)

    for i, (path, root, run_id, series) in enumerate(runs):
        root_title = ROOT_TITLES.get(root, os.path.basename(root))
        title = f"{root_title}"
        plot_run(axes[i][0], axes[i][1], axes[i][2], axes[i][3], title, series)

        run_dir = os.path.dirname(path)
        save_weight_plots(run_dir, run_id, OUT_WEIGHTS)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT, dpi=DPI)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
