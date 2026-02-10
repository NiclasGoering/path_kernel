#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# === BOILERPLATE PATH SETUP ===
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP

# === CONFIGURATION ===
# Global thresholds for analysis
# A path is "active" for a class if it supports at least this many samples
# Since P=97, max support is 97. Threshold=1 is "Any support". Threshold=5 is "Strong support".
SUPPORT_THRESHOLD = 1 

# === UTILS ===
def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def _build_full_modadd_dataset(p: int) -> ModularAdditionDataset:
    indices = torch.arange(p * p, dtype=torch.long)
    return ModularAdditionDataset(p=p, indices=indices)

def _build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    mlp_cfg = MLPConfig(
        d_in=d_in, d_out=d_out, width=width, depth=3,
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    model.eval()
    return model

def _load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

# === KERNEL COMPUTATION ===

def _compute_supports(model: ReLUMLP, loader: DataLoader, num_classes: int, width: int, device: torch.device, use_amp: bool) -> torch.Tensor:
    """Returns shape (num_classes, width, width) containing support counts."""
    supports = torch.zeros((num_classes, width, width), device=device, dtype=torch.float32)
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            _, gates, _, _ = model.forward_with_aux(x)
            g1, g2 = gates[:2] 
            
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                # Shape: (B, W, W) -> Dim 1 is g1 (i), Dim 2 is g2 (j)
                active_paths = (g1[:, :, None] * g2[:, None, :]) 
                
                for cls_idx in y.unique().tolist():
                    mask = (y == cls_idx)
                    if not mask.any(): continue
                    cls_supports = active_paths[mask].sum(dim=0)
                    supports[cls_idx] += cls_supports.float()
    return supports

def _compute_class_specific_weights(model: ReLUMLP, num_classes: int) -> torch.Tensor:
    """Returns effective path weight magnitude PER CLASS (C, i, j)."""
    w1 = model.hidden[0].weight # (W, d_in)
    w2 = model.hidden[1].weight # (W, W) -> (j, i)
    w3 = model.hidden[2].weight # (W, W)
    w4 = model.out.weight       # (C, W)

    w1_mag = torch.linalg.vector_norm(w1, dim=1) # (i)
    w2_mag = w2.abs() # (j, i)
    w_eff = w4 @ w3 
    w_eff_mag = w_eff.abs() # (c, j)

    # Broadcast to (c, i, j)
    # term1 (i) -> (1, i, 1)
    term1 = w1_mag.view(1, -1, 1)
    # term2 (j, i) -> transpose to (i, j) -> (1, i, j)
    term2 = w2_mag.t().unsqueeze(0) 
    # term3 (c, j) -> (c, 1, j)
    term3 = w_eff_mag.unsqueeze(1)
    
    return term1 * term2 * term3 

# === SELECTIVITY ANALYSIS ===

def _analyze_selectivity(supports: np.ndarray, threshold: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Analyzes how many classes each path supports.
    Input: (C, W, W)
    Output: 
      - active_class_count: (W, W) integer count of classes supported
      - mask_selective: (W, W) boolean, true if supports 1-3 classes
      - mask_poly: (W, W) boolean, true if supports > 10 classes
    """
    # Binarize support based on threshold
    has_support = (supports >= threshold) # (C, W, W)
    
    # Count classes per path
    active_class_count = has_support.sum(axis=0) # (W, W)
    
    # Define masks
    mask_selective = (active_class_count >= 1) & (active_class_count <= 4)
    mask_poly = (active_class_count >= 10)
    
    return active_class_count, mask_selective, mask_poly

# === PLOTTING ===

def _plot_conditioned_fidelity(output_dir: Path, s0: np.ndarray, s1: np.ndarray, 
                             mask_sel: np.ndarray, mask_poly: np.ndarray):
    """
    Plots Init vs Final Support, but split into two panels:
    Left: Selective Paths (Specialists)
    Right: Polysemantic Paths (Generalists)
    """
    # Flatten everything
    s0_flat = s0.reshape(-1) # (C*W*W)
    s1_flat = s1.reshape(-1)
    
    # We need to broadcast the masks (W, W) to (C, W, W) to filter the full support tensor
    # Or simpler: just repeat the mask for each class
    num_classes = s0.shape[0]
    mask_sel_exp = np.repeat(mask_sel[np.newaxis, :, :], num_classes, axis=0).ravel()
    mask_poly_exp = np.repeat(mask_poly[np.newaxis, :, :], num_classes, axis=0).ravel()
    
    # Filter points where init support > 0 (to see what happens to active paths)
    active_init = (s0_flat > 0)
    
    # Setup Data
    x_sel = s0_flat[active_init & mask_sel_exp]
    y_sel = s1_flat[active_init & mask_sel_exp]
    
    x_poly = s0_flat[active_init & mask_poly_exp]
    y_poly = s1_flat[active_init & mask_poly_exp]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot Selective
    ax = axes[0]
    if len(x_sel) > 0:
        hb = ax.hexbin(x_sel, y_sel, gridsize=40, bins='log', cmap='inferno', mincnt=1)
        fig.colorbar(hb, ax=ax, label='log10(count)')
        corr = np.corrcoef(x_sel, y_sel)[0, 1] if len(x_sel) > 1 else 0
        ax.set_title(f"SPECIALISTS (Active in 1-4 Classes)\nCorrelation: {corr:.4f}")
    else:
        ax.set_title("No Specialists found at Init")
    ax.set_xlabel("Init Support (Class C)")
    ax.set_ylabel("Final Support (Class C)")
    ax.plot([0, 100], [0, 100], 'w--', alpha=0.5)
    
    # Plot Polysemantic
    ax = axes[1]
    if len(x_poly) > 0:
        hb = ax.hexbin(x_poly, y_poly, gridsize=40, bins='log', cmap='viridis', mincnt=1)
        fig.colorbar(hb, ax=ax, label='log10(count)')
        corr = np.corrcoef(x_poly, y_poly)[0, 1] if len(x_poly) > 1 else 0
        ax.set_title(f"GENERALISTS (Active in 10+ Classes)\nCorrelation: {corr:.4f}")
    else:
        ax.set_title("No Generalists found at Init")
    ax.set_xlabel("Init Support (Class C)")
    ax.set_ylabel("Final Support (Class C)")
    ax.plot([0, 100], [0, 100], 'w--', alpha=0.5)
    
    fig.tight_layout()
    fig.savefig(output_dir / "plot_conditioned_fidelity.png", dpi=200)
    plt.close(fig)

def _plot_selectivity_impact(output_dir: Path, active_count_0: np.ndarray, w_final: np.ndarray):
    """
    X-Axis: Initial Selectivity (Number of active classes per path)
    Y-Axis: Max Final Weight Magnitude for that path (across any class)
    Hypothesis: Selective paths (low X) should have high Y.
    """
    # Max final weight per path
    # w_final is (C, W, W). Max over C -> (W, W)
    w_final_max = w_final.max(axis=0)
    
    x = active_count_0.ravel()
    y = w_final_max.ravel()
    
    # Filter only paths that were active at all
    mask = x > 0
    x = x[mask]
    y = y[mask]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(x) > 0:
        # Use discrete bins for X since it's a count
        hb = ax.hexbin(x, y, gridsize=40, bins='log', cmap='plasma', mincnt=1)
        fig.colorbar(hb, ax=ax, label='log10(count)')
    
    ax.set_xlabel("Initial Selectivity (# Active Classes)")
    ax.set_ylabel("Final Path Strength (Max Weight)")
    ax.set_title("Do Specialists win? (Selectivity vs Final Strength)")
    
    fig.tight_layout()
    fig.savefig(output_dir / "plot_selectivity_impact.png", dpi=200)
    plt.close(fig)

def _plot_selectivity_hist(output_dir: Path, counts0: np.ndarray, counts1: np.ndarray):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    bins = np.arange(0, 100, 2)
    ax.hist(counts0.ravel(), bins=bins, alpha=0.6, label='Init', color='blue')
    ax.hist(counts1.ravel(), bins=bins, alpha=0.6, label='Final', color='orange')
    
    ax.set_xlabel("# Active Classes per Path")
    ax.set_ylabel("Count of Paths")
    ax.set_title("Shift in Selectivity: Are paths becoming more specialized?")
    ax.legend()
    ax.set_yscale('log')
    
    fig.tight_layout()
    fig.savefig(output_dir / "plot_selectivity_hist.png", dpi=200)
    plt.close(fig)

# === MAIN ===

def main():
    # === PATHS ===
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/selectivity_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_init_path = base_dir / "checkpoints/model_init.pt"
    # Find latest checkpoint
    ckpt_final_path = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                             key=lambda p: int(p.stem.split("_")[-1]))[-1]
    
    print(f"Init: {ckpt_init_path}")
    print(f"Final: {ckpt_final_path}")
    
    # Load Config
    cfg = _load_json(config_path)
    p_val = int(cfg["data"]["p"])
    
    # Setup
    dataset = _build_full_modadd_dataset(p_val)
    loader = DataLoader(dataset, batch_size=4096*4, shuffle=False, num_workers=4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(cfg, dataset.d_in, p_val, device)
    
    # --- COMPUTATION ---
    print("Computing Init Stats...")
    _load_checkpoint(model, ckpt_init_path, device)
    s0 = _compute_supports(model, loader, p_val, model.cfg.width, device, use_amp=True).cpu().numpy()
    
    print("Computing Final Stats...")
    _load_checkpoint(model, ckpt_final_path, device)
    s1 = _compute_supports(model, loader, p_val, model.cfg.width, device, use_amp=True).cpu().numpy()
    w1 = _compute_class_specific_weights(model, p_val).detach().cpu().numpy()
    
    # --- SELECTIVITY ANALYSIS ---
    print("Analyzing Selectivity...")
    # Count how many classes each path supports (threshold > 1 sample)
    count0, mask_sel0, mask_poly0 = _analyze_selectivity(s0, threshold=SUPPORT_THRESHOLD)
    count1, _, _ = _analyze_selectivity(s1, threshold=SUPPORT_THRESHOLD)
    
    print(f"Found {mask_sel0.sum()} Selective Paths (1-4 classes)")
    print(f"Found {mask_poly0.sum()} Polysemantic Paths (10+ classes)")
    
    # --- PLOTTING ---
    
    # 1. Fidelity Conditioned on Selectivity
    # "Do selective paths preserve their class support better?"
    print("Plotting Conditioned Fidelity...")
    _plot_conditioned_fidelity(output_dir, s0, s1, mask_sel0, mask_poly0)
    
    # 2. Impact of Selectivity on Final Strength
    # "Do selective paths end up stronger?"
    print("Plotting Selectivity Impact...")
    _plot_selectivity_impact(output_dir, count0, w1)
    
    # 3. Shift in Selectivity
    # "Does the network become more selective over time?"
    print("Plotting Selectivity Histogram...")
    _plot_selectivity_hist(output_dir, count0, count1)
    
    print(f"Done. Results in {output_dir}")

if __name__ == "__main__":
    main()