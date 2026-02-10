#!/usr/bin/env python3
"""
proof_path_fusion_massive.py

H100 Version:
Validates "Path Equipartition" by sampling 5,000,000 pairs of paths.
Directly computes Activation Correlation vs Weight Difference for every pair.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP

def _build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    mlp_cfg = MLPConfig(
        d_in=d_in, d_out=d_out, width=width, depth=3,
        bias=bool(model_cfg.get("bias", True))
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    return model

def load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device)
    if "model_state" in state: state = state["model_state"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

# === MASSIVE SAMPLER ===

def compute_massive_path_stats(model, loader, device, num_pairs=5_000_000, batch_size=100_000):
    """
    Samples `num_pairs` of path pairs (Path A, Path B).
    Computes Corr(Act_A, Act_B) and |Weight_A - Weight_B|.
    """
    model.eval()
    width = model.cfg.width
    
    # 1. Pre-compute all Gate Activations for the full dataset (Fit in H100 RAM)
    # We need g1 (N, W) and g2 (N, W)
    print("Pre-computing activations...")
    g1_all, g2_all = [], []
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _, gates, _, _ = model.forward_with_aux(x)
            g1_all.append(gates[0])
            g2_all.append(gates[1])
            
    # Concatenate: Shape (Total_Samples, Width)
    G1 = torch.cat(g1_all, dim=0)
    G2 = torch.cat(g2_all, dim=0)
    
    # Pre-normalize gates for fast correlation
    # We want to correlate path vectors p_k = G1[:, i] * G2[:, j]
    # We can't pre-compute all paths (W^2 is too big for memory if we store vector).
    # Instead, we will compute path vectors on the fly in batches.
    
    # 2. Extract Weights
    # W2[j, i] corresponds to connection i->j
    W2 = model.hidden[1].weight.detach() # (Width, Width)
    
    # 3. Batch Sampling
    corrs = torch.zeros(num_pairs, device=device, dtype=torch.float32)
    dists = torch.zeros(num_pairs, device=device, dtype=torch.float32)
    
    print(f"Sampling {num_pairs} pairs in batches of {batch_size}...")
    
    num_batches = (num_pairs + batch_size - 1) // batch_size
    
    for b in tqdm(range(num_batches)):
        curr_batch = min(batch_size, num_pairs - b*batch_size)
        
        # Sample Pair A: (i1, j1) -> Path A
        # Sample Pair B: (i2, j2) -> Path B
        
        # Random indices
        idx_i1 = torch.randint(0, width, (curr_batch,), device=device)
        idx_j1 = torch.randint(0, width, (curr_batch,), device=device)
        
        idx_i2 = torch.randint(0, width, (curr_batch,), device=device)
        idx_j2 = torch.randint(0, width, (curr_batch,), device=device)
        
        # --- Compute Weights ---
        # w_a = W2[j1, i1], w_b = W2[j2, i2]
        w_a = W2[idx_j1, idx_i1]
        w_b = W2[idx_j2, idx_i2]
        
        # Weight Difference
        dists[b*batch_size : b*batch_size + curr_batch] = torch.abs(w_a - w_b)
        
        # --- Compute Correlation ---
        # Path Activation A = G1[:, i1] * G2[:, j1]  (Elementwise per sample)
        # We need efficient indexing. G1[:, idx_i1] returns (Samples, Batch)
        
        # Fetch columns: (Samples, Batch)
        g1_a = G1[:, idx_i1]
        g2_a = G2[:, idx_j1]
        path_a = g1_a * g2_a
        
        g1_b = G1[:, idx_i2]
        g2_b = G2[:, idx_j2]
        path_b = g1_b * g2_b
        
        # Normalize vectors (Center + Unit Norm)
        path_a = path_a - path_a.mean(dim=0, keepdim=True)
        path_a = torch.nn.functional.normalize(path_a, dim=0)
        
        path_b = path_b - path_b.mean(dim=0, keepdim=True)
        path_b = torch.nn.functional.normalize(path_b, dim=0)
        
        # Correlation = Dot product of normalized columns
        # sum(path_a * path_b, dim=0) -> (Batch,)
        batch_corrs = (path_a * path_b).sum(dim=0)
        
        corrs[b*batch_size : b*batch_size + curr_batch] = batch_corrs
        
    return corrs.cpu().numpy(), dists.cpu().numpy()

def plot_massive(ax, corr, dist, title):
    # Hexbin with log scale for massive density
    hb = ax.hexbin(corr, dist, gridsize=100, cmap='inferno', bins='log', mincnt=1)
    ax.set_title(title)
    ax.set_xlabel("Path Activation Correlation")
    ax.set_ylabel("Path Weight Difference")
    return hb

def main():
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/massive_fusion_proof")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} (Hope it's the H100!)")
    
    # Load Data (Full Training Set for accurate correlation)
    spec = ModularAdditionSpec(p=p, train_fraction=float(cfg["data"]["train_fraction"]))
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    # Huge batch for data loading
    loader = DataLoader(train_ds, batch_size=10000, shuffle=False)
    
    model = _build_model(cfg, train_ds.d_in, p, device)
    
    ckpts = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
    ckpt_init = base_dir / "checkpoints/model_init.pt"
    ckpt_final = ckpts[-1]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Init
    print("\n=== ANALYZING INITIALIZATION ===")
    load_checkpoint(model, ckpt_init, device)
    c_init, d_init = compute_massive_path_stats(model, loader, device, num_pairs=5_000_000)
    plot_massive(axes[0], c_init, d_init, "Init: 5 Million Path Pairs")
    
    # Final
    print("\n=== ANALYZING FINAL ===")
    load_checkpoint(model, ckpt_final, device)
    c_final, d_final = compute_massive_path_stats(model, loader, device, num_pairs=5_000_000)
    hb = plot_massive(axes[1], c_final, d_final, "Grokking: 5 Million Path Pairs")
    
    cb = fig.colorbar(hb, ax=axes, label='log10(Count)')
    fig.suptitle("The Law of Path Fusion: Fire Together, Wire Together", fontsize=16)
    
    plt.savefig(output_dir / "massive_fusion_h100.png", dpi=300) # High res for paper
    plt.close()
    
    print(f"Done. Saved to {output_dir}")

if __name__ == "__main__":
    main()