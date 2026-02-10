#!/usr/bin/env python3
"""
proof_fire_wire_full_network.py

Extends the "Fire Together, Wire Together" proof to all layers.
Generates a grid of plots:
Row 1: Initialization (Layer 1, Layer 2)
Row 2: Grokking (Layer 1, Layer 2)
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP

def _build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    mlp_cfg = MLPConfig(
        d_in=d_in, d_out=d_out, width=width, depth=3, # depth=3 means 2 hidden layers
        bias=bool(model_cfg.get("bias", True))
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    return model

def load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device)
    if "model_state" in state: state = state["model_state"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

def compute_layer_synchrony(model, loader, device, layer_idx):
    """
    Computes (Fire, Wire) stats for a specific hidden layer `layer_idx`.
    layer_idx = 0 -> First Hidden Layer. Outgoing weights are hidden[1].weight
    layer_idx = 1 -> Second Hidden Layer. Outgoing weights are hidden[2].weight (Output)
    """
    model.eval()
    
    # 1. Capture Activations (Fire)
    acts_list = []
    MAX_N = 2000
    total = 0
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            # forward_with_aux returns list of gates/activations
            _, gates, _, _ = model.forward_with_aux(x)
            
            # Use the gates for this layer
            g = gates[layer_idx] # (Batch, Width)
            
            acts_list.append(g.cpu())
            total += x.size(0)
            if total >= MAX_N: break
            
    # Matrix A: (Width, N_samples)
    A = torch.cat(acts_list)[:MAX_N].T
    
    # Correlation Matrix
    A_centered = A - A.mean(dim=1, keepdim=True)
    # Add epsilon to norm to avoid div-by-zero for dead neurons
    A_norm = A_centered / (A_centered.norm(dim=1, keepdim=True) + 1e-9)
    Corr = A_norm @ A_norm.T
    
    # 2. Capture Outgoing Weights (Wire)
    # The weights leaving layer `i` are in the matrix of layer `i+1`.
    # PyTorch Linear(in, out) stores weights as (Out, In).
    # So for Layer `i`, we need the columns of Layer `i+1` weight matrix.
    
    # Next layer index
    next_layer = layer_idx + 1
    if next_layer >= len(model.hidden):
        print(f"Warning: No outgoing weights for layer {layer_idx} (it's the last one?)")
        return None, None

    W_next = model.hidden[next_layer].weight.detach().cpu() # (Width_Next, Width_Curr)
    W_vectors = W_next.T # (Width_Curr, Width_Next) -> Rows are outgoing vectors for each neuron
    
    # Euclidean Distance Matrix
    w_norm_sq = (W_vectors**2).sum(dim=1, keepdim=True)
    Dist = torch.sqrt(torch.clamp(w_norm_sq + w_norm_sq.T - 2 * (W_vectors @ W_vectors.T), min=1e-9))
    
    return Corr.numpy(), Dist.numpy()

def plot_hex(ax, corr, dist, title):
    # Flatten upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    x = corr[mask]
    y = dist[mask]
    
    # Filter NaNs (dead neurons)
    valid = ~np.isnan(x)
    x = x[valid]
    y = y[valid]
    
    hb = ax.hexbin(x, y, gridsize=50, cmap='inferno', bins='log', mincnt=1)
    ax.set_title(title, fontsize=10)
    return hb

def main():
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/synchrony_full")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    spec = ModularAdditionSpec(p=p, train_fraction=float(cfg["data"]["train_fraction"]))
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    loader = DataLoader(train_ds, batch_size=2048, shuffle=True)
    
    model = _build_model(cfg, train_ds.d_in, p, device)
    
    ckpts = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
    ckpt_init = base_dir / "checkpoints/model_init.pt"
    ckpt_final = ckpts[-1]
    
    # Depth 3 means 2 hidden layers to analyze
    # Layer 0 (Hidden 1) -> W1 -> Layer 1 (Hidden 2) -> W2 -> Output
    layers_to_plot = [0, 1] 
    rows = 2 # Init, Final
    cols = len(layers_to_plot)
    
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 8), squeeze=False)
    
    # === INITIALIZATION ===
    print("Analyzing Init...")
    load_checkpoint(model, ckpt_init, device)
    for i, l_idx in enumerate(layers_to_plot):
        c, d = compute_layer_synchrony(model, loader, device, l_idx)
        plot_hex(axes[0, i], c, d, f"Init: Layer {l_idx+1}\n(Independence)")
        if i == 0: axes[0, i].set_ylabel("Weight Dist (Wire)")
    
    # === FINAL ===
    print("Analyzing Final...")
    load_checkpoint(model, ckpt_final, device)
    for i, l_idx in enumerate(layers_to_plot):
        c, d = compute_layer_synchrony(model, loader, device, l_idx)
        hb = plot_hex(axes[1, i], c, d, f"Final: Layer {l_idx+1}\n(Synchronization)")
        axes[1, i].set_xlabel("Act Correlation (Fire)")
        if i == 0: axes[1, i].set_ylabel("Weight Dist (Wire)")

    # Global Colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(hb, cax=cbar_ax, label='log10(Pair Count)')
    
    fig.suptitle("Propagation of Order: Synchronization Across Layers", fontsize=14)
    plt.savefig(output_dir / "full_network_synchrony.png", dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved to {output_dir}")

if __name__ == "__main__":
    main()