#!/usr/bin/env python3
"""
proof_fusion_timeline.py

Generates a vertical timeline of the "Path Fusion" process.
For every checkpoint (or a subsample), it samples 2M path pairs and plots
the Synchronization Triangle (Activation Correlation vs Weight Difference).
"""

from __future__ import annotations
import json
import sys
import os
from pathlib import Path
import bisect
import csv
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

# === BOILERPLATE ===
# Ensure project root is in path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP

def _build_model(cfg, d_in, d_out, device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    mlp_cfg = MLPConfig(
        d_in=d_in, d_out=d_out, width=width, depth=3,
        bias=bool(model_cfg.get("bias", True))
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    return model

def load_checkpoint(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    if "model_state" in state: state = state["model_state"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

def compute_massive_path_stats(model, loader, device, num_pairs=100_000_000, batch_size=262144):
    """
    Samples num_pairs of paths and returns (Correlation, WeightDiff) vectors.
    Optimized for high-throughput GPU execution.
    """
    model.eval()
    width = model.cfg.width
    
    # 1. Pre-compute activations for full dataset
    g1_all, g2_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _, gates, _, _ = model.forward_with_aux(x)
            g1_all.append(gates[0])
            g2_all.append(gates[1])
            
    G1 = torch.cat(g1_all, dim=0)
    G2 = torch.cat(g2_all, dim=0)
    
    W2 = model.hidden[1].weight.detach()
    
    corrs = torch.zeros(num_pairs, device=device, dtype=torch.float32)
    dists = torch.zeros(num_pairs, device=device, dtype=torch.float32)
    
    num_batches = (num_pairs + batch_size - 1) // batch_size
    
    # Disable tqdm for inner loop to keep logs clean
    for b in range(num_batches):
        curr_batch = min(batch_size, num_pairs - b*batch_size)
        
        # Random indices
        idx_i1 = torch.randint(0, width, (curr_batch,), device=device)
        idx_j1 = torch.randint(0, width, (curr_batch,), device=device)
        idx_i2 = torch.randint(0, width, (curr_batch,), device=device)
        idx_j2 = torch.randint(0, width, (curr_batch,), device=device)
        
        # Weights
        w_a = W2[idx_j1, idx_i1]
        w_b = W2[idx_j2, idx_i2]
        dists[b*batch_size : b*batch_size + curr_batch] = torch.abs(w_a - w_b)
        
        # Correlations
        g1_a = G1[:, idx_i1]; g2_a = G2[:, idx_j1]
        path_a = g1_a * g2_a
        
        g1_b = G1[:, idx_i2]; g2_b = G2[:, idx_j2]
        path_b = g1_b * g2_b
        
        # Normalize
        path_a = path_a - path_a.mean(dim=0, keepdim=True)
        path_a = torch.nn.functional.normalize(path_a, dim=0)
        
        path_b = path_b - path_b.mean(dim=0, keepdim=True)
        path_b = torch.nn.functional.normalize(path_b, dim=0)
        
        batch_corrs = (path_a * path_b).sum(dim=0)
        corrs[b*batch_size : b*batch_size + curr_batch] = batch_corrs
        
    return corrs.cpu().numpy(), dists.cpu().numpy()

def _load_metrics(metrics_path: Path):
    rows = []
    with metrics_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                epoch = float(row.get("epoch", "nan"))
                test_acc = float(row.get("test_acc", "nan"))
            except ValueError:
                continue
            if math.isnan(epoch) or math.isnan(test_acc):
                continue
            rows.append((epoch, test_acc))
    return rows

def _first_epoch_at_thresholds(metrics, thresholds):
    hits = []
    for threshold in thresholds:
        hit_epoch = None
        for epoch, test_acc in metrics:
            if test_acc >= threshold:
                hit_epoch = int(round(epoch))
                break
        hits.append((threshold, hit_epoch))
    return hits

def _select_checkpoint(epoch_targets, ckpt_by_epoch, epochs_sorted):
    selected = []
    for threshold, epoch in epoch_targets:
        if epoch is None:
            selected.append((threshold, None, None))
            continue
        if epoch in ckpt_by_epoch:
            selected.append((threshold, epoch, ckpt_by_epoch[epoch]))
            continue
        idx = bisect.bisect_left(epochs_sorted, epoch)
        if idx < len(epochs_sorted):
            chosen_epoch = epochs_sorted[idx]
            selected.append((threshold, chosen_epoch, ckpt_by_epoch[chosen_epoch]))
        else:
            selected.append((threshold, None, None))
    return selected

def main():
    # === CONFIGURATION ===
    # Set this to your run directory
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width512_analysis_1201_2/20260112_181753_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    metrics_path = base_dir / "metrics.csv"
    output_dir = Path("/home/goring/path_kernel/fusion_timeline")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data Loader (Large batch for speed)
    spec = ModularAdditionSpec(p=p, train_fraction=float(cfg["data"]["train_fraction"]))
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    loader = DataLoader(train_ds, batch_size=10000, shuffle=False)
    
    model = _build_model(cfg, train_ds.d_in, p, device)
    
    # === CHECKPOINT DISCOVERY ===
    ckpt_init = base_dir / "checkpoints/model_init.pt"
    ckpt_final = base_dir / "checkpoints/model_final.pt"
    ckpt_dir = base_dir / "analysis/checkpoints"
    # Find all 'model_epoch_N.pt' files and sort by N
    ckpts = sorted(ckpt_dir.glob("model_epoch_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
    
    all_ckpts = []
    if ckpt_init.exists():
        all_ckpts.append(("Initialization (Epoch 0)", ckpt_init))

    metrics = _load_metrics(metrics_path)
    thresholds = [0.02,0.05,0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99,1.0]
    epoch_targets = _first_epoch_at_thresholds(metrics, thresholds)

    ckpt_by_epoch = {int(p.stem.split("_")[-1]): p for p in ckpts}
    epochs_sorted = sorted(ckpt_by_epoch.keys())
    selected = _select_checkpoint(epoch_targets, ckpt_by_epoch, epochs_sorted)

    for threshold, epoch, ckpt in selected:
        if ckpt is None:
            print(f"Skipping threshold {threshold:.2f}: no matching checkpoint found.")
            continue
        all_ckpts.append((f"Test acc >= {threshold:.2f} (Epoch {epoch})", ckpt))

    if ckpt_final.exists():
        all_ckpts.append(("Final Model", ckpt_final))
    elif ckpts:
        final_epoch = int(ckpts[-1].stem.split("_")[-1])
        all_ckpts.append((f"Final (Epoch {final_epoch})", ckpts[-1]))
    
    print(f"Found {len(all_ckpts)} checkpoints.")
    
    # === PLOTTING ===
    # Vertical Stack: 1 Column, N Rows
    # We make the figure tall. 4 inches per row.
    nrows = len(all_ckpts)
    fig, axes = plt.subplots(nrows, 1, figsize=(6, 4 * nrows))
    if nrows == 1: axes = [axes]
    
    print("Starting generation loop...")
    
    for i, (name, ckpt) in enumerate(all_ckpts):
        ax = axes[i]
            
        print(f"[{i+1}/{nrows}] Processing {name}...")
        load_checkpoint(model, ckpt, device)
        
        # Compute Stats (2M pairs is a good balance for timeline)
        corr, dist = compute_massive_path_stats(model, loader, device, num_pairs=2_000_000)
        
        # Plot Hexbin
        # Extent ensures all plots share the exact same scale for comparison
        hb = ax.hexbin(corr, dist, gridsize=80, cmap='inferno', bins='log', mincnt=1, extent=[-0.3, 1.05, 0, 4.0])
        
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_ylabel("Weight Diff (|w_a - w_b|)")
        
        # Only label x-axis on the very last plot to reduce clutter
        if i == nrows - 1:
            ax.set_xlabel("Path Correlation (Fire Together)")
        else:
            ax.set_xticklabels([])
            
        # Add visual guide lines
        ax.set_xlim(-0.3, 1.05)
        ax.set_ylim(0, 4.2)
        ax.axvline(1.0, color='white', linestyle='--', alpha=0.3)
        ax.text(0.05, 0.9, f"N={len(corr)//1000000}M", transform=ax.transAxes, color='white', fontsize=9)

    plt.tight_layout()
    # Save with high limit for pixels since it's tall
    plt.savefig(output_dir / "fusion_timeline_vertical2.png", dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"Timeline saved to {output_dir / 'fusion_timeline2_vertical.png'}")

if __name__ == "__main__":
    main()
