#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# === BOILERPLATE ===
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset
from src.models.mlp import MLPConfig, ReLUMLP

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

# === SUBNETWORK GEOMETRY METRICS ===

def _compute_class_geometry(model: ReLUMLP, loader: DataLoader, num_classes: int, device: torch.device):
    """
    Computes the 'Centroid' gate vector for each class and their correlations.
    Also computes the 'tightness' (variance) of each class cluster.
    """
    # Accumulators
    class_gate_sum = torch.zeros((num_classes, model.cfg.width), device=device)
    class_count = torch.zeros((num_classes,), device=device)
    
    # Store all gates to compute intra-class variance later? 
    # Too big. Let's compute means first, then variance in a second pass if needed.
    # Actually, let's just use the means to visualize the "Macro" structure.
    
    # We focus on the Layer 1 -> Layer 2 path gates. 
    # Gate vector G_flat = Flatten(g1[i] * g2[j]) is too big (65k).
    # Let's compute correlations without materializing the full 65k vector.
    # Sim(A, B) = <Ga, Gb> / (|Ga||Gb|)
    # <Ga, Gb> = sum_{i,j} (g1_a_i * g2_a_j) * (g1_b_i * g2_b_j)
    #          = (g1_a . g1_b) * (g2_a . g2_b)
    # This is a cool trick! The inner product of path vectors factorizes.
    
    # 1. Compute Mean Gate Vectors per layer per class
    # g1_mean: (C, W), g2_mean: (C, W)
    g1_sum = torch.zeros((num_classes, model.cfg.width), device=device)
    g2_sum = torch.zeros((num_classes, model.cfg.width), device=device)
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            _, gates, _, _ = model.forward_with_aux(x)
            g1, g2 = gates[:2]
            
            # One-hot aggregation
            for c in range(num_classes):
                mask = (y == c)
                if mask.any():
                    g1_sum[c] += g1[mask].sum(dim=0)
                    g2_sum[c] += g2[mask].sum(dim=0)
                    class_count[c] += mask.sum()
    
    g1_mean = g1_sum / class_count.unsqueeze(1).clamp(min=1)
    g2_mean = g2_sum / class_count.unsqueeze(1).clamp(min=1)
    
    # 2. Compute Class-Class Similarity Matrix in Path Space
    # Sim(C_a, C_b) = <MeanPath_a, MeanPath_b> (Normalized)
    # = <g1_a, g1_b> * <g2_a, g2_b>
    
    # Cosine Similarity of the means
    # First normalize the layer means
    g1_norm = g1_mean / g1_mean.norm(dim=1, keepdim=True)
    g2_norm = g2_mean / g2_mean.norm(dim=1, keepdim=True)
    
    sim_g1 = g1_norm @ g1_norm.T
    sim_g2 = g2_norm @ g2_norm.T
    
    # Path Similarity = Elementwise product of layer similarities
    # Note: This is an approximation of the mean inner product, but accurate for "Centroid" analysis.
    path_sim_matrix = sim_g1 * sim_g2 
    
    return path_sim_matrix.cpu().numpy()

def _compute_intraclass_tightness(model: ReLUMLP, loader: DataLoader, num_classes: int, device: torch.device):
    """
    Computes the average Hamming similarity between pairs of inputs IN THE SAME CLASS.
    This is the "Hamming Collapse" metric.
    """
    total_sim = 0.0
    count = 0
    
    # Approximation: Batched computation
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, gates, _, _ = model.forward_with_aux(x)
            g1, g2 = gates[:2]
            
            # For each class in batch
            for c in y.unique():
                mask = (y == c)
                if mask.sum() < 2: continue
                
                g1_c = g1[mask]
                g2_c = g2[mask]
                
                # Compute pairwise dot products
                # Sim_path(a, b) = (g1_a . g1_b) * (g2_a . g2_b)
                # We want Hamming (0/1), so just dot product of binary gates is "Shared Active Paths"
                # Normalize by total active paths? Or Jaccard?
                # Let's stick to Cosine for stability.
                
                g1_n = g1_c / g1_c.norm(dim=1, keepdim=True).clamp(min=1e-6)
                g2_n = g2_c / g2_c.norm(dim=1, keepdim=True).clamp(min=1e-6)
                
                s1 = g1_n @ g1_n.T
                s2 = g2_n @ g2_n.T
                s_path = s1 * s2
                
                # Off-diagonal elements only
                n = s_path.size(0)
                off_diag = s_path.flatten()[1:].view(n-1, n+1)[:, :-1].reshape(n, n-1)
                
                total_sim += off_diag.mean().item()
                count += 1
                
    return total_sim / max(count, 1)

# === PLOTTING ===

def _plot_subnetwork_map(output_dir: Path, matrix_init: np.ndarray, matrix_final: np.ndarray):
    """
    Heatmap of Class x Class similarity.
    This reveals the 'Shape' of the solution.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Init
    im0 = axes[0].imshow(matrix_init, cmap='viridis', vmin=0, vmax=1)
    axes[0].set_title("Init: Subnetwork Overlap\n(The 'Soup')")
    axes[0].set_xlabel("Class ID")
    axes[0].set_ylabel("Class ID")
    
    # Final
    im1 = axes[1].imshow(matrix_final, cmap='viridis', vmin=0, vmax=1)
    axes[1].set_title("Final: Subnetwork Overlap\n(The 'Crystal')")
    axes[1].set_xlabel("Class ID")
    
    fig.colorbar(im1, ax=axes, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "plot_subnetwork_structure.png", dpi=200)
    plt.close(fig)

def main():
    # === CONFIG ===
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/structural_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(cfg, p*2, p, device)
    
    # Data
    indices = torch.arange(p * p, dtype=torch.long)
    dataset = ModularAdditionDataset(p=p, indices=indices)
    
    loader = DataLoader(dataset, batch_size=4096, shuffle=False)
    
    # --- ANALYSIS ---
    
    # Init
    print("Analyzing Init...")
    _load_checkpoint(model, base_dir / "checkpoints/model_init.pt", device)
    sim_init = _compute_class_geometry(model, loader, p, device)
    tight_init = _compute_intraclass_tightness(model, loader, p, device)
    
    # Final
    print("Analyzing Final...")
    ckpt_final = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                        key=lambda p: int(p.stem.split("_")[-1]))[-1]
    _load_checkpoint(model, ckpt_final, device)
    sim_final = _compute_class_geometry(model, loader, p, device)
    tight_final = _compute_intraclass_tightness(model, loader, p, device)
    
    # --- PLOTS & STATS ---
    print("Plotting Structure Map...")
    _plot_subnetwork_map(output_dir, sim_init, sim_final)
    
    print("\n=== Universal Grokking Metrics ===")
    print(f"Subnetwork Crystallization (Intra-Class Sim): {tight_init:.4f} -> {tight_final:.4f}")
    
    # Compute Diagonal Dominance (Self-Sim vs Other-Sim)
    # Exclude diagonal for "Other"
    mask = ~np.eye(p, dtype=bool)
    avg_cross_sim_init = sim_init[mask].mean()
    avg_cross_sim_final = sim_final[mask].mean()
    
    print(f"Subnetwork Separation (Cross-Class Sim):    {avg_cross_sim_init:.4f} -> {avg_cross_sim_final:.4f}")
    print(f"Differentiation Ratio (Self/Cross):         {1.0/avg_cross_sim_init:.2f} -> {1.0/avg_cross_sim_final:.2f}")

    print(f"Results saved to {output_dir}")

if __name__ == "__main__":
    main()